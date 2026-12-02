"""Observe Decode SSE in the gateway or an isolated local reader process."""

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import signal
import struct
import sys
import tempfile
from time import monotonic, monotonic_ns

import aiohttp


FRAME = struct.Struct('!I')
MAX_FRAME_BYTES = 16 * 2**20
HTTP_TIMEOUT_S = 480
CONNECTION_KEEPALIVE_S = 4
CHILD_START_TIMEOUT_S = 20
CHILD_STOP_TIMEOUT_S = 5


async def read_d_stream(session, port, body, request_id, tokens, stamps, groups, body_clock=None, transport=None,
                        progress=None):
    """Append observed token IDs and SSE-line timestamps to caller-owned lists."""
    url = f'http://127.0.0.1:{port}/v1/completions'
    stream = None
    if body_clock is not None:
        body_clock.watching += 1
    try:
        async with session.post(url, json=body, headers={'x-request-id': request_id}) as response:
            if not response.ok:
                raise RuntimeError(f'D returned HTTP {response.status}')
            stream = response.content
            offset = 0
            async for raw in stream:
                if body_clock is not None:
                    offset += len(raw)
                if not raw.startswith(b'data:') or raw.strip() == b'data: [DONE]':
                    continue
                reader_ns = monotonic_ns() if body_clock is not None else None
                payload = json.loads(raw[5:])
                if not isinstance(payload, dict):
                    raise RuntimeError('D returned an invalid SSE payload')
                if 'error' in payload:
                    raise RuntimeError('D signaled an SSE error')
                choices = payload.get('choices', [])
                if not isinstance(choices, list) or any(not isinstance(choice, dict) for choice in choices):
                    raise RuntimeError('D returned invalid SSE choices')
                for choice in choices:
                    incoming = choice.get('token_ids')
                    if incoming:
                        if not isinstance(incoming, list) or any(type(token) is not int for token in incoming):
                            raise RuntimeError('D returned invalid SSE token IDs')
                        observed = monotonic()
                        tokens.extend(incoming)
                        stamps.extend([observed] * len(incoming))
                        groups.append(len(incoming))
                        if progress is not None:
                            progress(len(tokens), observed)
                        if body_clock is not None:
                            receive_ns = body_clock.arrival(stream, offset)
                            transport.append((len(incoming), incoming[-1], receive_ns, reader_ns, round(observed * 1e9)))
    finally:
        if body_clock is not None:
            body_clock.finish(stream)


@dataclass(frozen=True)
class DecodeStreamReceipt:
    forwarded_at: float
    d_submit: float
    stream_finish: float
    tokens: list[int]
    stamps: list[float]
    groups: list[int]
    error: str | None
    transport: list | None = None


async def _read_frame(reader):
    size = FRAME.unpack(await reader.readexactly(FRAME.size))[0]
    if not 0 < size <= MAX_FRAME_BYTES:
        raise ValueError('Invalid Decode IPC frame size')
    return json.loads(await reader.readexactly(size))


async def _write_frame(writer, payload):
    data = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()
    if len(data) > MAX_FRAME_BYTES:
        raise ValueError('Decode IPC frame exceeds its size limit')
    writer.write(FRAME.pack(len(data)))
    writer.write(data)
    await writer.drain()


async def _close_writer(writer):
    writer.close()
    try:
        await writer.wait_closed()
    except OSError:
        pass


class IsolatedDecodeClient:
    """Own a Decode SSE reader with a persistent HTTP session and private IPC."""

    def __init__(self, cpus=None, body_clock=False):
        self.cpus = cpus
        self.body_clock = body_clock
        self.observe_transport = False
        self._room = None
        self._child = None

    async def __aenter__(self):
        if self._room is not None:
            raise RuntimeError('The isolated Decode client is already open')
        self._room = tempfile.TemporaryDirectory(prefix='moe-dstream-', dir='/tmp')
        socket = str(Path(self._room.name) / 'd.sock')
        command = [sys.executable, '-m', __spec__.name, '--serve', socket]
        if self.body_clock:
            command.append('--body-clock')
        if self.cpus:
            command = ['taskset', '--cpu-list', self.cpus, *command]
        try:
            self._child = await asyncio.create_subprocess_exec(
                *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            ready = await asyncio.wait_for(self._child.stdout.readline(), CHILD_START_TIMEOUT_S)
            if ready != b'READY\n':
                raise RuntimeError('The isolated Decode reader did not report readiness')
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        try:
            if self._child and self._child.returncode is None:
                try:
                    self._child.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(self._child.wait(), CHILD_STOP_TIMEOUT_S)
                except TimeoutError:
                    try:
                        self._child.kill()
                    except ProcessLookupError:
                        pass
                    await self._child.wait()
        finally:
            if self._room:
                self._room.cleanup()
            self._child = self._room = None

    async def stream(self, port, body, request_id, progress=None):
        """Forward a request and retain partial observations on HTTP errors."""
        if self._child is None or self._room is None or self._child.returncode is not None:
            raise RuntimeError('The isolated Decode reader is unavailable')
        forwarded = monotonic()
        writer = None
        try:
            reader, writer = await asyncio.open_unix_connection(str(Path(self._room.name) / 'd.sock'))
            await _write_frame(writer, {'port': port, 'body': body, 'request_id': request_id,
                                        'observe_transport': self.observe_transport, 'progress': progress is not None})
            async with asyncio.timeout(HTTP_TIMEOUT_S + 5):
                reply = await _read_frame(reader)
                while progress is not None and 'progress' in reply:
                    progress(*reply['progress'])
                    reply = await _read_frame(reader)
            if 'd_submit' not in reply:
                raise RuntimeError('The isolated Decode reader rejected the request frame')
            return DecodeStreamReceipt(forwarded_at=forwarded, **reply)
        except (ValueError, TypeError, OSError, asyncio.IncompleteReadError) as error:
            raise RuntimeError(f'Isolated Decode IPC failed ({type(error).__name__})') from error
        finally:
            if writer is not None:
                await _close_writer(writer)


async def _observe(session, request, body_clock, progress):
    tokens, stamps, groups = [], [], []
    d_submit = monotonic()
    error = None
    if not request.get('observe_transport'):
        body_clock = None
    transport = [] if body_clock is not None else None
    try:
        await read_d_stream(session, request['port'], request['body'], request['request_id'], tokens, stamps, groups,
                            body_clock, transport, progress)
    except RuntimeError as exc:
        error = str(exc)
    except (aiohttp.ClientError, TimeoutError, KeyError, ValueError, TypeError, AttributeError) as exc:
        error = f'D stream failed ({type(exc).__name__})'
    return {'d_submit': d_submit, 'stream_finish': monotonic(), 'tokens': tokens,
            'stamps': stamps, 'groups': groups, 'error': error, 'transport': transport}


async def _handle(session, reader, writer, body_clock):
    tasks = ()
    try:
        request = await _read_frame(reader)
        port = request['port']
        if type(port) is not int or not 0 < port <= 65535 or not isinstance(request['body'], dict):
            raise ValueError('Invalid Decode IPC request')
        previous = 0.0

        def report(count, stamp):
            nonlocal previous
            if stamp - previous < .05:
                return
            previous = stamp
            frame = json.dumps({'progress': [count, stamp]}, separators=(',', ':')).encode()
            writer.write(FRAME.pack(len(frame)) + frame)

        progress = report if request.get('progress') else None
        observation = asyncio.create_task(_observe(session, request, body_clock, progress))
        disconnected = asyncio.create_task(reader.read(1))
        tasks = observation, disconnected
        completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if observation in completed and disconnected not in completed:
            await _write_frame(writer, observation.result())
    except (ValueError, KeyError, TypeError, asyncio.IncompleteReadError, OSError):
        # The parent treats an incomplete reply as a failed D attempt. No raw
        # request or malformed server payload is printed by this subprocess.
        pass
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await _close_writer(writer)


async def _serve(socket, observe_body):
    body_clock = None
    if observe_body:
        from ..sd_phase_straggler_discovery.delivery import BodyClock

        body_clock = BodyClock()
        body_clock.install()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    clients = set()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=HTTP_TIMEOUT_S),
                                     connector=aiohttp.TCPConnector(limit=0,keepalive_timeout=CONNECTION_KEEPALIVE_S),
                                     trust_env=False) as session:
        def handle_connection(reader, writer):
            task = asyncio.create_task(_handle(session, reader, writer, body_clock))
            clients.add(task)
            task.add_done_callback(clients.discard)

        async with await asyncio.start_unix_server(handle_connection, path=socket):
            print('READY', flush=True)
            await stop.wait()
        pending = list(clients)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', required=True)
    parser.add_argument('--body-clock', action='store_true')
    args = parser.parse_args()
    asyncio.run(_serve(args.serve, args.body_clock))


if __name__ == '__main__':
    main()
