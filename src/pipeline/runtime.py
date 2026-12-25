"""Minimal Holoscan-style streaming runtime.

WHAT IT IS FOR
The "engine" that moves frames through the processing stations. A *frame* is the data for one
picture. A *pipeline* is stages in a row, like a factory line; an *operator* is one station on
that line; a *queue* is the small waiting tray between two stations.

WHERE IT SITS
It does no ultrasound maths itself. The real stations live in ``operators.py``
(RF source -> beamform -> enhance -> AI inference -> sink). This file only runs them, hands each
frame from one station to the next, and times them. ``scripts/run_pipeline.py`` uses it.

Mirrors the Holoscan programming model (Operator -> flows -> Application) so the
operators can be dropped into a real Holoscan app unchanged (see
``holoscan_app.py``).  Each operator runs in its own thread connected by small
bounded queues (back-pressure, like Holoscan's double-buffer connectors), so
acquisition, GPU processing, inference and display overlap in time.

WORDS USED HERE
* Holoscan: NVIDIA's software kit for live sensor pipelines.
* thread: a separate line of work inside one program; several can be in progress at once.
* bounded queue: a tray that holds only a few frames (2 unless told otherwise).
* back-pressure: when a tray is full, the station filling it has to wait, so a fast station
  cannot pile up frames faster than a slow one can take them.
* latency: the time one frame takes to get through.
* throughput / fps: finished frames per second.
"""
from __future__ import annotations

import queue
import threading
import time

from src.metrics import LatencyStats

# A special one-of-a-kind marker meaning "no more frames". It travels down the queues behind the
# last frame, and each station's thread ends when it receives it.
_STOP = object()


# The blank template for one station. The real stations (in operators.py) fill in these methods.
class Operator:
    name = "op"               # the label under which this station's timings are stored

    def setup(self):          # allocate / warm up
        # Called once before any frame. "Warm up" = do slow first-time work in advance.
        pass

    def compute(self, frame):  # frame: dict -> dict (or None to drop)
        # The station's actual job, called once per frame. A frame is a Python dictionary (a set
        # of named boxes of data). Returning None means "do not pass this frame on"; run() and
        # run_serial() below both check for that.
        raise NotImplementedError

    def teardown(self):
        # Called once after the last frame, to tidy up. Nothing to do unless a station adds it.
        pass


# A "source" is the first station: it makes frames instead of receiving them, standing in for
# the ADC (the chip that turns the probe's voltages into numbers).
class SourceOperator(Operator):
    """Generates frames. Return None from ``generate`` to end the stream."""

    def generate(self, i):
        # Make frame number i (0, 1, 2, ...). Each real source writes its own version.
        raise NotImplementedError

    def compute(self, frame):
        # The run methods below call generate(), not this; it just hands a frame back unchanged.
        return frame


# The whole assembly line: it holds the stations in order and runs them.
class Application:
    def __init__(self, sync=None, queue_depth=2):
        self.ops: list[Operator] = []          # the stations, first to last
        # The GPU (graphics processor) works in the background: Python can carry on before the
        # GPU has finished. sync is a function that waits for it, so that stopwatch readings are
        # honest. If none is given (for example on a CPU), it does nothing.
        self.sync = sync or (lambda: None)
        self.depth = queue_depth               # how many frames each queue can hold
        self.stats = LatencyStats()            # notebook of how long each station took

    def add_flow(self, *ops):
        """Linear flow: add_flow(src, a, b, sink)."""
        # Append the stations in the order given, skipping any already there. The first one must
        # be a source. Returning self allows chaining: Application().add_flow(...).run()
        self.ops.extend(o for o in ops if o not in self.ops)
        return self

    # ---------- pipelined (threaded) execution ----------
    # All stations work at the same time, each on a different frame, like a real factory line.
    #
    #   source thread --qs[0]--> station thread --qs[1]--> station thread --> ... --> sink thread
    #
    # max_frames: stop after this many frames (sooner if the source runs out).
    # Returns the number of finished frames, the total seconds, fps and the timings.
    def run(self, max_frames=100):
        src, rest = self.ops[0], self.ops[1:]  # the source, then all the other stations
        # Let every station get ready before the clock starts.
        for o in self.ops:
            o.setup()
        # The trays between stations: qs[0] goes from the source to the first station after it,
        # qs[1] from that one to the next, and so on.
        qs = [queue.Queue(self.depth) for _ in self.ops]
        t_start = time.perf_counter()          # perf_counter is a precise stopwatch, in seconds
        # Count of finished frames. It is a one-item list so that the function inside this one
        # can change the number.
        n_out = [0]
        # Errors raised inside the threads. Without this, one failing station would leave the
        # others waiting for ever and the program would freeze.
        errors = []

        # Job of the source thread: make frames and put them on the first tray.
        def src_loop():
            try:
                for i in range(max_frames):
                    if errors:                 # a station failed: stop making frames
                        break
                    t = time.perf_counter()
                    f = src.generate(i)
                    if f is None:              # the source has nothing more to give
                        break
                    f["_t_in"] = time.perf_counter()  # note when this frame entered the line
                    self.stats.add(src.name, f["_t_in"] - t)
                    qs[0].put(f)               # waits here while the tray is full
            except Exception as e:
                errors.append(e)
            finally:
                qs[0].put(_STOP)               # tell the next station that this is the end

        # Job of each of the other threads: take a frame, work on it, pass it on, repeat.
        # k is the station's position in `rest` (0 = the first station after the source).
        def op_loop(k):
            op, qin = rest[k], qs[k]
            # The tray for this station's results. The last station has none.
            qout = qs[k + 1] if k + 1 < len(rest) else None
            while True:
                f = qin.get()                  # waits here while the tray is empty
                if f is _STOP:
                    # Pass the stop marker down the line, then end this thread.
                    if qout is not None:
                        qout.put(_STOP)
                    return
                if errors:                     # something failed: just empty the tray
                    continue
                # Do the station's job and time it, including the wait for the GPU. The GPU is
                # shared, so this wait can include work that other stations have given it.
                t = time.perf_counter()
                try:
                    out = op.compute(f)
                    self.sync()
                except Exception as e:         # remember it; it is raised again after all threads end
                    errors.append(e)
                    continue
                self.stats.add(op.name, time.perf_counter() - t)
                if qout is None:
                    # Last station: the frame is finished. "end_to_end" is its latency, from
                    # entering the line to leaving it, including time spent waiting in trays.
                    self.stats.add("end_to_end", time.perf_counter() - f["_t_in"])
                    n_out[0] += 1
                elif out is not None:          # None = the station dropped this frame
                    qout.put(out)

        # qs[k] feeds rest[k]; qs[len(rest)] unused
        # One thread for the source plus one for each other station. "daemon" means such a thread
        # will not by itself keep Python running when the main program quits.
        threads = [threading.Thread(target=src_loop, daemon=True)] + [
            threading.Thread(target=op_loop, args=(k,), daemon=True) for k in range(len(rest))
        ]
        # Start them all, then wait ("join") until every one of them has finished.
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t_start   # "wall clock" time: real seconds that passed
        for o in self.ops:
            o.teardown()
        if errors:
            raise errors[0]
        # fps = throughput: finished frames divided by total time. The latency summary gives, in
        # milliseconds for each station, the mean, p50 (half were faster), p95 (95 out of 100 were
        # at least this fast) and max. It leaves out the first 2 timings (warm-up) when a station
        # has more than 4.
        return dict(frames=n_out[0], wall_s=wall, fps=n_out[0] / wall, latency=self.stats.summary())

    # ---------- serial execution: true per-frame latency ----------
    # No threads and no queues: one frame goes through every station before the next one starts.
    # Fewer frames get done per second, but it shows how long one frame takes on its own, with no
    # waiting in trays. The source's own time is not included in "end_to_end".
    def run_serial(self, max_frames=50):
        src, rest = self.ops[0], self.ops[1:]
        for o in self.ops:
            o.setup()
        t_start = time.perf_counter()
        n = 0                                  # frames finished
        for i in range(max_frames):
            f = src.generate(i)
            if f is None:
                break
            t0 = f["_t_in"] = time.perf_counter()  # start the stopwatch for this frame
            # Hand the frame from station to station, timing each one.
            for op in rest:
                if f is None:                  # the station before dropped this frame
                    break
                t = time.perf_counter()
                f = op.compute(f)
                self.sync()
                self.stats.add(op.name, time.perf_counter() - t)
            else:                              # reached only if the frame was not dropped
                self.stats.add("end_to_end", time.perf_counter() - t0)
                n += 1
        wall = time.perf_counter() - t_start
        for o in self.ops:
            o.teardown()
        # Same kind of result as run().
        return dict(frames=n, wall_s=wall, fps=n / wall, latency=self.stats.summary())
