import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pynput import keyboard as pynput_keyboard

from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QImage
from PySide6.QtWidgets import QApplication, QWidget


# ============================================================
# PROJECT PATHS
# ============================================================

# Always use the folder containing this Python file.
# This prevents problems when VSCode runs the program
# from a different working directory.

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Starting window size.
# 4:3 matches the webcam frame nicely.

WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720

# Camera → keyboard coordinate mapping.
#
# These values define the usable hand area.
# We can calibrate this properly later.

CAMERA_X_MIN = 0.05
CAMERA_X_MAX = 0.95

CAMERA_Y_MIN = 0.05
CAMERA_Y_MAX = 0.95

# Fingertip smoothing.
#
# Higher = reacts faster but can shake more.
# Lower = smoother but more lag.

SMOOTHING_ALPHA = 0.35

# Time finger must remain over a key.

# Downward finger movement required to press a key.
# MediaPipe coordinates are normalized from 0.0 to 1.0.

TAP_THRESHOLD = 0.030

# How far the finger must move back up before another
# press is allowed.

TAP_RELEASE_THRESHOLD = 0.015


# ============================================================
# KEYBOARD LAYOUT
# ============================================================

KEYBOARD_ROWS = [

    [
        ("1", "CHAR", 1),
        ("2", "CHAR", 1),
        ("3", "CHAR", 1),
        ("4", "CHAR", 1),
        ("5", "CHAR", 1),
        ("6", "CHAR", 1),
        ("7", "CHAR", 1),
        ("8", "CHAR", 1),
        ("9", "CHAR", 1),
        ("0", "CHAR", 1),
        ("-", "CHAR", 1),
        ("=", "CHAR", 1),
        ("BACK", "BACKSPACE", 1.8),
    ],

    [
        ("Q", "CHAR", 1),
        ("W", "CHAR", 1),
        ("E", "CHAR", 1),
        ("R", "CHAR", 1),
        ("T", "CHAR", 1),
        ("Y", "CHAR", 1),
        ("U", "CHAR", 1),
        ("I", "CHAR", 1),
        ("O", "CHAR", 1),
        ("P", "CHAR", 1),
        ("[", "CHAR", 1),
        ("]", "CHAR", 1),
        ("\\", "CHAR", 1),
    ],

    [
        ("CAPS", "CAPS", 1.8),
        ("A", "CHAR", 1),
        ("S", "CHAR", 1),
        ("D", "CHAR", 1),
        ("F", "CHAR", 1),
        ("G", "CHAR", 1),
        ("H", "CHAR", 1),
        ("J", "CHAR", 1),
        ("K", "CHAR", 1),
        ("L", "CHAR", 1),
        (";", "CHAR", 1),
        ("'", "CHAR", 1),
        ("ENTER", "ENTER", 1.9),
    ],

    [
        ("SHIFT", "SHIFT", 2.2),
        ("Z", "CHAR", 1),
        ("X", "CHAR", 1),
        ("C", "CHAR", 1),
        ("V", "CHAR", 1),
        ("B", "CHAR", 1),
        ("N", "CHAR", 1),
        ("M", "CHAR", 1),
        (",", "CHAR", 1),
        (".", "CHAR", 1),
        ("/", "CHAR", 1),
        ("SHIFT", "SHIFT", 2.2),
    ],

    [
        ("TAB", "TAB", 1.6),
        ("SPACE", "SPACE", 7.0),
        ("BACK", "BACKSPACE", 1.6),
    ],
]


# ============================================================
# HAND CONNECTIONS
# ============================================================

# Used only for drawing the hand skeleton on screen.

HAND_CONNECTIONS = [

    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # Middle
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # Ring
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # Pinky
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    # Palm
    (0, 17),
]


# ============================================================
# MAIN WINDOW
# ============================================================

class VirtualKeyboardWindow(QWidget):

    def __init__(self):

        super().__init__()

        # ----------------------------------------------------
        # WINDOW
        # ----------------------------------------------------

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )

        self.setWindowFlags(flags)

        # The window is allowed to show without taking focus
        # away from the application underneath.

        self.setAttribute(
            Qt.WidgetAttribute.WA_ShowWithoutActivating,
            True
        )

        self.setMinimumSize(800, 600)

        self.resize(
            WINDOW_WIDTH,
            WINDOW_HEIGHT
        )

        # ----------------------------------------------------
        # CAMERA
        # ----------------------------------------------------

        self.camera = cv2.VideoCapture(
            CAMERA_INDEX,
            cv2.CAP_DSHOW
        )

        if not self.camera.isOpened():

            self.camera.release()

            self.camera = cv2.VideoCapture(
                CAMERA_INDEX
            )

        if not self.camera.isOpened():

            raise RuntimeError(
                "Could not open webcam."
            )

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        # ----------------------------------------------------
        # CAMERA IMAGE
        # ----------------------------------------------------

        self.camera_image = None

        # ----------------------------------------------------
        # MEDIAPIPE
        # ----------------------------------------------------

        base_options = python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,

            running_mode=(
                vision.RunningMode.VIDEO
            ),

            num_hands=1,

            min_hand_detection_confidence=0.5,

            min_hand_presence_confidence=0.5,

            min_tracking_confidence=0.5
        )

        self.landmarker = (
            vision.HandLandmarker
            .create_from_options(options)
        )

        # ----------------------------------------------------
        # TIMESTAMP
        # ----------------------------------------------------

        self.last_timestamp = 0

        # ----------------------------------------------------
        # HAND
        # ----------------------------------------------------

        self.hand_points = []

        self.finger_x = None
        self.finger_y = None

        # ----------------------------------------------------
        # SMOOTHING
        # ----------------------------------------------------

        self.filtered_x = None
        self.filtered_y = None

        # ----------------------------------------------------
        # KEYBOARD
        # ----------------------------------------------------

        self.keys = []

        self.rebuild_keyboard()

        # ----------------------------------------------------
        # DWELL
        # ----------------------------------------------------

        self.current_key = None

        # The fingertip's vertical position when the press begins.
        self.tap_origin_y = None

        # Prevent repeated presses while holding the finger down.
        self.tap_fired = False

        # Used to display the tap progress bar.
        self.tap_progress = 0.0

        # ----------------------------------------------------
        # KEYBOARD STATE
        # ----------------------------------------------------

        self.caps_lock = False
        self.shift = False

        self.keyboard = (
            pynput_keyboard.Controller()
        )

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        self.status_text = (
            "Show your hand to the camera"
        )

        # ----------------------------------------------------
        # ESC LISTENER
        # ----------------------------------------------------

        self.exit_requested = False

        self.listener = (
            pynput_keyboard.Listener(
                on_press=self.on_global_key
            )
        )

        self.listener.start()

        # ----------------------------------------------------
        # CAMERA UPDATE TIMER
        # ----------------------------------------------------

        self.timer = QTimer()

        self.timer.timeout.connect(
            self.update_frame
        )

        # ~60 FPS target.
        #
        # MediaPipe may naturally run slower depending
        # on your machine.

        self.timer.start(15)

    # ========================================================
    # GLOBAL KEY
    # ========================================================

    def on_global_key(self, key):

        if key == pynput_keyboard.Key.esc:

            self.exit_requested = True

    # ========================================================
    # KEYBOARD GEOMETRY
    # ========================================================

    def rebuild_keyboard(self):

        self.keys.clear()

        width = self.width()
        height = self.height()

        if width <= 0 or height <= 0:
            return

        gap = 8

        # Longest keyboard row.
        longest_row_units = 13.8

        available_width = width - 80

        unit_width = (
            available_width
            - 12 * gap
        ) / longest_row_units

        unit_width = min(
            unit_width,
            62
        )

        key_height = 58

        total_keyboard_height = (
            len(KEYBOARD_ROWS)
            * key_height
            +
            (len(KEYBOARD_ROWS) - 1)
            * gap
        )

        start_y = (
            height
            - total_keyboard_height
            - 40
        )

        for row_index, row in enumerate(
            KEYBOARD_ROWS
        ):

            total_units = sum(
                key[2]
                for key in row
            )

            total_width = (
                total_units * unit_width
                +
                (len(row) - 1) * gap
            )

            start_x = (
                width - total_width
            ) / 2

            x = start_x

            y = (
                start_y
                +
                row_index
                * (key_height + gap)
            )

            for label, action, multiplier in row:

                key_width = (
                    multiplier
                    * unit_width
                )

                rect = QRectF(
                    x,
                    y,
                    key_width,
                    key_height
                )

                self.keys.append(
                    {
                        "label": label,
                        "action": action,
                        "rect": rect
                    }
                )

                x += (
                    key_width
                    + gap
                )

    # ========================================================
    # RESIZE
    # ========================================================

    def resizeEvent(self, event):

        self.rebuild_keyboard()

        super().resizeEvent(event)

    # ========================================================
    # FIND KEY UNDER FINGER
    # ========================================================

    def key_at(self, x, y):

        for key in self.keys:

            if key["rect"].contains(
                x,
                y
            ):

                return key

        return None

    # ========================================================
    # MAP CAMERA → WINDOW
    # ========================================================

    @staticmethod
    def map_value(
        value,
        input_min,
        input_max,
        output_min,
        output_max
    ):

        if input_max == input_min:

            return output_min

        normalized = (
            value - input_min
        ) / (
            input_max - input_min
        )

        normalized = max(
            0.0,
            min(1.0, normalized)
        )

        return (
            output_min
            +
            normalized
            * (
                output_max
                - output_min
            )
        )

    # ========================================================
    # TYPE KEY
    # ========================================================

    def type_key(self, key):

        action = key["action"]

        label = key["label"]

        # ----------------------------------------------------
        # Normal character
        # ----------------------------------------------------

        if action == "CHAR":

            character = label

            if character.isalpha():

                if self.caps_lock != self.shift:

                    character = character.upper()

                else:

                    character = character.lower()

            try:

                self.keyboard.press(
                    character
                )

                self.keyboard.release(
                    character
                )

            except Exception as exc:

                print(
                    "Typing error:",
                    exc
                )

            # Shift is a one-shot modifier.

            if self.shift:

                self.shift = False

        # ----------------------------------------------------
        # BACKSPACE
        # ----------------------------------------------------

        elif action == "BACKSPACE":

            self.keyboard.press(
                pynput_keyboard.Key.backspace
            )

            self.keyboard.release(
                pynput_keyboard.Key.backspace
            )

        # ----------------------------------------------------
        # ENTER
        # ----------------------------------------------------

        elif action == "ENTER":

            self.keyboard.press(
                pynput_keyboard.Key.enter
            )

            self.keyboard.release(
                pynput_keyboard.Key.enter
            )

        # ----------------------------------------------------
        # SPACE
        # ----------------------------------------------------

        elif action == "SPACE":

            self.keyboard.press(
                pynput_keyboard.Key.space
            )

            self.keyboard.release(
                pynput_keyboard.Key.space
            )

        # ----------------------------------------------------
        # TAB
        # ----------------------------------------------------

        elif action == "TAB":

            self.keyboard.press(
                pynput_keyboard.Key.tab
            )

            self.keyboard.release(
                pynput_keyboard.Key.tab
            )

        # ----------------------------------------------------
        # CAPS LOCK
        # ----------------------------------------------------

        elif action == "CAPS":

            self.caps_lock = (
                not self.caps_lock
            )

        # ----------------------------------------------------
        # SHIFT
        # ----------------------------------------------------

        elif action == "SHIFT":

            self.shift = (
                not self.shift
            )

        print(
            f"Typed: {label} | "
            f"CAPS={self.caps_lock} | "
            f"SHIFT={self.shift}"
        )

    # ========================================================
    # UPDATE FINGER POSITION
    # ========================================================

    def process_finger(self, normalized_x, normalized_y):

        # --------------------------------------------------------
        # 1. Smooth fingertip movement
        # --------------------------------------------------------

        if self.filtered_x is None:
            self.filtered_x = normalized_x
            self.filtered_y = normalized_y

        else:
            self.filtered_x = (
                SMOOTHING_ALPHA * normalized_x
                + (1 - SMOOTHING_ALPHA) * self.filtered_x
            )

            self.filtered_y = (
                SMOOTHING_ALPHA * normalized_y
                + (1 - SMOOTHING_ALPHA) * self.filtered_y
            )

        # --------------------------------------------------------
        # 2. Map camera coordinates to window coordinates
        # --------------------------------------------------------

        screen_x = self.map_value(
            self.filtered_x,
            CAMERA_X_MIN,
            CAMERA_X_MAX,
            0,
            self.width()
        )

        screen_y = self.map_value(
            self.filtered_y,
            CAMERA_Y_MIN,
            CAMERA_Y_MAX,
            0,
            self.height()
        )

        self.finger_x = int(screen_x)
        self.finger_y = int(screen_y)

        # --------------------------------------------------------
        # 3. Find the key underneath the fingertip
        # --------------------------------------------------------

        hovered_key = self.key_at(
            self.finger_x,
            self.finger_y
        )

        # --------------------------------------------------------
        # 4. Finger is not over a key
        # --------------------------------------------------------

        if hovered_key is None:

            self.current_key = None
            self.tap_origin_y = None
            self.tap_fired = False
            self.tap_progress = 0.0

            self.status_text = "Move finger over a key"

            return

        # --------------------------------------------------------
        # 5. Detect whether we entered a different key
        # --------------------------------------------------------

        different_key = (
            self.current_key is None
            or hovered_key["label"] != self.current_key["label"]
            or hovered_key["action"] != self.current_key["action"]
        )

        if different_key:

            self.current_key = hovered_key

            # Establish the starting position for this key.
            self.tap_origin_y = self.filtered_y

            self.tap_fired = False
            self.tap_progress = 0.0

        # --------------------------------------------------------
        # 6. Detect the downward press
        # --------------------------------------------------------

        if not self.tap_fired:

            # Moving the finger upward establishes a new baseline.
            # In image coordinates, smaller Y means higher up.

            self.tap_origin_y = min(
                self.tap_origin_y,
                self.filtered_y
            )

            downward_movement = (
                self.filtered_y - self.tap_origin_y
            )

            self.tap_progress = max(
                0.0,
                min(
                    1.0,
                    downward_movement / TAP_THRESHOLD
                )
            )

            # Trigger only once per press.
            if downward_movement >= TAP_THRESHOLD:

                self.type_key(hovered_key)

                self.tap_fired = True
                self.tap_progress = 1.0

                self.status_text = (
                    f"Pressed: {hovered_key['label']} "
                    "| Lift to re-arm"
                )

            else:

                self.status_text = (
                    f"Ready: {hovered_key['label']} "
                    "| Move finger down"
                )

        # --------------------------------------------------------
        # 7. Wait for the finger to lift before re-arming
        # --------------------------------------------------------

        else:

            downward_movement = (
                self.filtered_y - self.tap_origin_y
            )

            release_level = (
                TAP_THRESHOLD - TAP_RELEASE_THRESHOLD
            )

            if downward_movement <= release_level:

                # Finger returned sufficiently close to its
                # starting position. The next tap is allowed.

                self.tap_fired = False
                self.tap_origin_y = self.filtered_y
                self.tap_progress = 0.0

                self.status_text = (
                    f"Ready: {hovered_key['label']} "
                    "| Move finger down"
                )

            else:

                self.tap_progress = 1.0

                self.status_text = (
                    f"Pressed: {hovered_key['label']} "
                    "| Lift to re-arm"
                )

    # ========================================================
    # UPDATE CAMERA + MEDIAPIPE
    # ========================================================

    def update_frame(self):

        # ----------------------------------------------------
        # Exit
        # ----------------------------------------------------

        if self.exit_requested:

            QApplication.quit()

            return

        # ----------------------------------------------------
        # Camera
        # ----------------------------------------------------

        success, frame = (
            self.camera.read()
        )

        if not success:

            self.status_text = (
                "Camera frame unavailable"
            )

            self.update()

            return

        # ----------------------------------------------------
        # Mirror camera
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )

        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # ----------------------------------------------------
        # Create QImage for display
        # ----------------------------------------------------

        self.camera_image = QImage(
            rgb_frame.data,
            rgb_frame.shape[1],
            rgb_frame.shape[0],
            rgb_frame.strides[0],
            QImage.Format.Format_RGB888
        ).copy()

        # ----------------------------------------------------
        # MediaPipe Image
        # ----------------------------------------------------

        mp_image = mp.Image(
            image_format=(
                mp.ImageFormat.SRGB
            ),
            data=rgb_frame
        )

        # ----------------------------------------------------
        # Timestamp
        # ----------------------------------------------------

        timestamp = (
            time.monotonic_ns()
            // 1_000_000
        )

        if timestamp <= self.last_timestamp:

            timestamp = (
                self.last_timestamp + 1
            )

        self.last_timestamp = timestamp

        # ----------------------------------------------------
        # Detect hand
        # ----------------------------------------------------

        result = (
            self.landmarker
            .detect_for_video(
                mp_image,
                timestamp
            )
        )

        # ----------------------------------------------------
        # No hand
        # ----------------------------------------------------

        if not result.hand_landmarks:

            self.hand_points = []

            self.filtered_x = None

            self.filtered_y = None

            self.finger_x = None

            self.finger_y = None

            self.current_key = None

            self.tap_origin_y = None
            self.tap_fired = False
            self.tap_progress = 0.0

            self.status_text = (
                "Show your hand to the camera"
            )

            self.update()

            return

        # ----------------------------------------------------
        # First hand
        # ----------------------------------------------------

        hand = result.hand_landmarks[0]

        # ----------------------------------------------------
        # Convert all landmarks
        # ----------------------------------------------------

        self.hand_points = []

        for landmark in hand:

            x = int(
                landmark.x
                * self.width()
            )

            y = int(
                landmark.y
                * self.height()
            )

            self.hand_points.append(
                (x, y)
            )

        # ----------------------------------------------------
        # Index finger tip
        #
        # Landmark 8 = index finger tip.
        # ----------------------------------------------------

        fingertip = hand[8]

        self.process_finger(
            fingertip.x,
            fingertip.y
        )

        # ----------------------------------------------------
        # Redraw
        # ----------------------------------------------------

        self.update()

    # ========================================================
    # PAINT EVERYTHING
    # ========================================================

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        # ====================================================
        # CAMERA BACKGROUND
        # ====================================================

        if self.camera_image is not None:

            painter.drawImage(
                self.rect(),
                self.camera_image
            )

        else:

            painter.fillRect(
                self.rect(),
                QColor(0, 0, 0)
            )

        # ====================================================
        # DARK OVERLAY
        # ====================================================

        # Slight darkening makes the keyboard easier to see.

        painter.fillRect(
            self.rect(),
            QColor(0, 0, 0, 35)
        )

        # ====================================================
        # HAND SKELETON
        # ====================================================

        if self.hand_points:

            painter.setPen(
                QPen(
                    QColor(
                        0,
                        255,
                        200,
                        180
                    ),
                    2
                )
            )

            for start, end in (
                HAND_CONNECTIONS
            ):

                if (
                    start
                    < len(self.hand_points)
                    and
                    end
                    < len(self.hand_points)
                ):

                    x1, y1 = (
                        self.hand_points[start]
                    )

                    x2, y2 = (
                        self.hand_points[end]
                    )

                    painter.drawLine(
                        x1,
                        y1,
                        x2,
                        y2
                    )

            # Small circles at landmarks.

            painter.setPen(
                Qt.PenStyle.NoPen
            )

            painter.setBrush(
                QColor(
                    0,
                    255,
                    200,
                    180
                )
            )

            for x, y in self.hand_points:

                painter.drawEllipse(
                    x - 3,
                    y - 3,
                    6,
                    6
                )

        # ====================================================
        # FINGERTIP CURSOR
        # ====================================================

        if (
            self.finger_x is not None
            and
            self.finger_y is not None
        ):

            # Outer circle

            painter.setPen(
                QPen(
                    QColor(
                        255,
                        255,
                        255,
                        230
                    ),
                    3
                )
            )

            painter.setBrush(
                QColor(
                    0,
                    255,
                    200,
                    170
                )
            )

            painter.drawEllipse(
                self.finger_x - 12,
                self.finger_y - 12,
                24,
                24
            )

        # ====================================================
        # STATUS HUD
        # ====================================================

        painter.setPen(
            Qt.PenStyle.NoPen
        )

        painter.setBrush(
            QColor(
                10,
                10,
                15,
                190
            )
        )

        hud_rect = QRectF(
            20,
            20,
            390,
            75
        )

        painter.drawRoundedRect(
            hud_rect,
            16,
            16
        )

        painter.setPen(
            QColor(
                245,
                245,
                245
            )
        )

        painter.setFont(
            QFont(
                "Segoe UI",
                11
            )
        )

        painter.drawText(
            38,
            52,
            self.status_text
        )

        painter.setPen(
            QColor(
                190,
                190,
                190
            )
        )

        painter.setFont(
            QFont(
                "Segoe UI",
                9
            )
        )

        painter.drawText(
            38,
            76,
            "ESC = close"
        )

        # ====================================================
        # CAMERA INDICATOR
        # ====================================================

        painter.setPen(
            Qt.PenStyle.NoPen
        )

        painter.setBrush(
            QColor(
                220,
                60,
                60,
                230
            )
        )

        painter.drawEllipse(
            self.width() - 120,
            28,
            12,
            12
        )

        painter.setPen(
            QColor(
                255,
                255,
                255
            )
        )

        painter.setFont(
            QFont(
                "Segoe UI",
                9
            )
        )

        painter.drawText(
            self.width() - 100,
            39,
            "CAMERA"
        )

        # ====================================================
        # KEYBOARD PANEL
        # ====================================================

        if not self.keys:

            painter.end()

            return

        min_x = min(
            key["rect"].left()
            for key in self.keys
        )

        min_y = min(
            key["rect"].top()
            for key in self.keys
        )

        max_x = max(
            key["rect"].right()
            for key in self.keys
        )

        max_y = max(
            key["rect"].bottom()
            for key in self.keys
        )

        keyboard_panel = QRectF(
            min_x - 22,
            min_y - 22,
            (max_x - min_x) + 44,
            (max_y - min_y) + 44
        )

        # Translucent panel

        painter.setPen(
            QPen(
                QColor(
                    255,
                    255,
                    255,
                    45
                ),
                1
            )
        )

        painter.setBrush(
            QColor(
                5,
                10,
                18,
                160
            )
        )

        painter.drawRoundedRect(
            keyboard_panel,
            26,
            26
        )

        # ====================================================
        # DRAW KEYS
        # ====================================================

        for key in self.keys:

            rect = key["rect"]

            is_hovered = (
                self.current_key is not None
                and
                key["label"]
                ==
                self.current_key["label"]
                and
                key["action"]
                ==
                self.current_key["action"]
            )

            # ------------------------------------------------
            # NORMAL KEY
            # ------------------------------------------------

            if is_hovered:

                painter.setBrush(
                    QColor(
                        0,
                        210,
                        170,
                        125
                    )
                )

                painter.setPen(
                    QPen(
                        QColor(
                            0,
                            255,
                            200,
                            230
                        ),
                        2
                    )
                )

            else:

                painter.setBrush(
                    QColor(
                        25,
                        30,
                        40,
                        180
                    )
                )

                painter.setPen(
                    QPen(
                        QColor(
                            255,
                            255,
                            255,
                            60
                        ),
                        1
                    )
                )

            painter.drawRoundedRect(
                rect,
                10,
                10
            )

            # --------------------------------------------------------
            # TAP PROGRESS
            # --------------------------------------------------------

            if is_hovered and self.tap_progress > 0:

                progress_width = (
                    rect.width() * self.tap_progress
                )

                progress_rect = QRectF(
                    rect.left(),
                    rect.bottom() - 5,
                    progress_width,
                    5
                )

                painter.setPen(Qt.PenStyle.NoPen)

                painter.setBrush(
                    QColor(0, 255, 200, 220)
                )

                painter.drawRoundedRect(
                    progress_rect,
                    2,
                    2
                )

            # ------------------------------------------------
            # KEY TEXT
            # ------------------------------------------------

            painter.setPen(
                QColor(
                    245,
                    245,
                    245
                )
            )

            if len(key["label"]) > 3:

                font_size = 9

            else:

                font_size = 14

            painter.setFont(
                QFont(
                    "Segoe UI",
                    font_size,
                    QFont.Weight.Bold
                )
            )

            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                key["label"]
            )

        painter.end()

    # ========================================================
    # CLEANUP
    # ========================================================

    def cleanup(self):

        try:

            self.timer.stop()

        except Exception:
            pass

        try:

            self.listener.stop()

        except Exception:
            pass

        try:

            self.landmarker.close()

        except Exception:
            pass

        try:

            self.camera.release()

        except Exception:
            pass

    # ========================================================
    # CLOSE EVENT
    # ========================================================

    def closeEvent(self, event):

        self.cleanup()

        event.accept()


# ============================================================
# DOWNLOAD MODEL
# ============================================================

def ensure_model():

    if MODEL_PATH.exists():

        print(
            "Found:",
            MODEL_PATH
        )

        return

    print(
        "hand_landmarker.task not found."
    )

    print(
        "Downloading MediaPipe hand model..."
    )

    try:

        urllib.request.urlretrieve(
            MODEL_URL,
            MODEL_PATH
        )

    except Exception as exc:

        print(
            "Model download failed:"
        )

        print(exc)

        print(
            "\nDownload manually from:"
        )

        print(MODEL_URL)

        sys.exit(1)

    print(
        "Model downloaded successfully."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    ensure_model()

    # --------------------------------------------------------
    # Qt
    # --------------------------------------------------------

    app = QApplication(sys.argv)

    # --------------------------------------------------------
    # Window
    # --------------------------------------------------------

    window = VirtualKeyboardWindow()

    # --------------------------------------------------------
    # Center window on screen
    # --------------------------------------------------------

    screen = (
        app.primaryScreen()
    )

    if screen is not None:

        screen_geometry = (
            screen.availableGeometry()
        )

        x = (
            screen_geometry.center().x()
            -
            window.width() // 2
        )

        y = (
            screen_geometry.center().y()
            -
            window.height() // 2
        )

        window.move(
            x,
            y
        )

    # --------------------------------------------------------
    # Show
    # --------------------------------------------------------

    window.show()

    # --------------------------------------------------------
    # Run Qt
    # --------------------------------------------------------

    exit_code = app.exec()

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    window.cleanup()

    sys.exit(exit_code)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()