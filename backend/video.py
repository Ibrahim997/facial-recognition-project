import time

import av

from backend.service import smooth


def analyze(file, skip, service):
    start = time.perf_counter()
    timeline = []
    previous = []
    people = set()
    gallery = service.gallery.vectors()
    try:
        with av.open(
            file,
            mode="r",
            options={
                "protocol_whitelist": "file_disabled",
                "format_whitelist": "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
            },
        ) as container:
            if not container.streams.video:
                raise ValueError("There is no video track in this file.")
            track = container.streams.video[0]
            rate = float(track.average_rate or 25)
            if track.cctx.width * track.cctx.height > 4_194_304:
                raise ValueError("Use a smaller clip, preferably 720p or 1080p.")

            for i, frame in enumerate(container.decode(track)):
                if i == 0:
                    first = frame.time or 0
                    w, h = frame.width, frame.height
                seconds = frame.time - first if frame.time is not None else i / rate
                if (frame.width, frame.height) != (w, h):
                    raise ValueError("Video dimensions changed during playback.")
                if i >= 3600 or seconds > 120:
                    raise ValueError("Use a clip up to 120 seconds and 3,600 frames.")

                # Keep the last boxes on frames between predictions.
                process = i % skip == 0
                if process:
                    with service.lock:
                        previous = smooth(
                            previous, service.recognize(frame.to_image(), gallery)
                        )
                    people.update(f["name"] for f in previous)
                timeline.append(dict(time=round(seconds, 5), faces=previous, processed=process))
    except (av.error.FFmpegError, OSError, EOFError, ZeroDivisionError) as exc:
        raise ValueError("Cannot decode this clip. Try an H.264 MP4 or WebM file.") from exc
    if not timeline:
        raise ValueError("Video contains no readable frames.")

    elapsed = time.perf_counter() - start
    with service.lock:
        service.record("Video", f"{len(timeline)} frames · every {skip} frames")
        service.requests += 1
    return dict(
        width=w,
        height=h,
        timeline=timeline,
        identities=sorted(people),
        skip=skip,
        processing_fps=round(len(timeline) / elapsed, 2),
        latency_ms=round(1000 * elapsed, 2),
        frames=len(timeline),
        processed=sum(t["processed"] for t in timeline),
    )
