"""
NeuroLens — Raspberry Pi Camera MJPEG Server
Streams full-sensor-FOV video from PiCamera2 over HTTP for browser-based obstacle detection.
"""

from flask import Flask, Response
from flask_cors import CORS
from picamera2 import Picamera2
import io
import time
import threading

app = Flask(__name__)
CORS(app)

# ── Camera Configuration ──────────────────────────────────────────────
picam2 = Picamera2()

# Full sensor readout at native resolution, then downscale stream to 640x480
# This prevents the zoomed-in center-crop behaviour
config = picam2.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    raw={"size": picam2.sensor_resolution}  # full sensor readout
)

# Force full FOV — no center crop
picam2.configure(config)

# Set ScalerCrop to full sensor area
full_res = picam2.camera_properties['PixelArraySize']
picam2.set_controls({"ScalerCrop": (0, 0, full_res[0], full_res[1])})

picam2.start()

# ── MJPEG Streaming ───────────────────────────────────────────────────

def generate_frames():
    """Generate MJPEG frames from the Pi camera."""
    import cv2
    while True:
        frame = picam2.capture_array()
        # Fix portrait orientation → rotate to landscape
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.033)  # ~30 FPS


@app.route('/stream')
def stream():
    """MJPEG stream endpoint."""
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/')
def index():
    """Health check endpoint."""
    return 'NeuroLens Pi Camera Server — OK'


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, threaded=True)
