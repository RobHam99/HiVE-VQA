import os
import numpy as np


# YUV -> RGB conversion parameters (KR, KG, KB, CU, CV) for each colour standard
COLOUR_MATRICES = {
    'UHD': (0.2627, 0.6780, 0.0593, 1.8814, 1.4746),  # BT.2020
    'HD': (0.2126, 0.7152, 0.0722, 1.7720, 1.5748),   # BT.709
    'SD': (0.299, 0.587, 0.114, 1.772, 1.402),        # BT.601
}


class YUVFile:
    """
    Reads frames from a raw planar YUV file and converts them to RGB.

    Raw YUV files have no header, so the frame size and format must be given.
    `get_batch` returns frames in the same format as decord's
    `VideoReader.get_batch(indices).asnumpy()`: uint8 RGB of shape (T, H, W, 3),
    so YUV videos go through exactly the same preprocessing as other videos.
    """

    def __init__(self, file_path, width, height, pixel_format="yuv420p", bit_depth=8, resolution="HD", full_range=False):
        """
        Args:
            file_path (str): Path to the YUV file.
            width (int): Frame width.
            height (int): Frame height.
            pixel_format (str): Chroma subsampling. Supported: "yuv420p", "yuv422p", "yuv444p".
            bit_depth (int): 8 or 10. 10-bit samples are stored as 16-bit little-endian words.
            resolution (str): Selects the YUV to RGB conversion matrix:
                'UHD' (BT.2020), 'HD' (BT.709) or 'SD' (BT.601).
            full_range (bool): True if samples use the full range (0-255 for 8-bit). False
                (default) for limited range (Y 16-235, UV 16-240 for 8-bit), which most video uses.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        if bit_depth == 8:
            self.dtype = np.dtype(np.uint8)
        elif bit_depth == 10:
            self.dtype = np.dtype('<u2')
        else:
            raise ValueError("Bit depth must be either 8 or 10.")

        if pixel_format == "yuv420p":
            uv_width, uv_height = (width + 1) // 2, (height + 1) // 2
        elif pixel_format == "yuv422p":
            uv_width, uv_height = (width + 1) // 2, height
        elif pixel_format == "yuv444p":
            uv_width, uv_height = width, height
        else:
            raise ValueError("Unsupported pixel format. Supported: 'yuv420p', 'yuv422p', 'yuv444p'.")

        if resolution not in COLOUR_MATRICES:
            raise ValueError(f"Unsupported resolution. Supported: {list(COLOUR_MATRICES)}.")

        self.file_path = file_path
        self.width = width
        self.height = height
        self.pixel_format = pixel_format
        self.bit_depth = bit_depth
        self.resolution = resolution
        self.full_range = full_range
        self.uv_width = uv_width
        self.uv_height = uv_height

        self.y_size = width * height
        self.uv_size = uv_width * uv_height
        self.frame_size = (self.y_size + 2 * self.uv_size) * self.dtype.itemsize  # in bytes
        self.num_frames = os.path.getsize(file_path) // self.frame_size

    def __len__(self):
        return self.num_frames

    def read_frames(self, indices):
        """
        Reads the given frames as YUV, with U and V up-sampled to the size of Y.

        Args:
            indices (sequence of int): Frame indices to read (may repeat or be unordered).

        Returns:
            numpy.ndarray: float32 array of shape (T, H, W, 3), scaled to the full [0, 1]
                range (limited-range input is expanded).
        """
        frames = np.empty((len(indices), self.height, self.width, 3), dtype=np.float32)
        max_value = 2 ** self.bit_depth - 1
        scale = 2 ** (self.bit_depth - 8)  # limited-range levels are defined for 8-bit

        with open(self.file_path, "rb") as yuv_file:
            for i, idx in enumerate(indices):
                idx = int(idx)
                if not 0 <= idx < self.num_frames:
                    raise IndexError(f"Frame index {idx} is out of bounds. Total number of frames: {self.num_frames}")

                yuv_file.seek(idx * self.frame_size)
                frame = np.frombuffer(yuv_file.read(self.frame_size), dtype=self.dtype)
                if self.bit_depth == 10:
                    frame = frame & 0x3FF  # mask out unused bits
                frame = frame.astype(np.float32)  # avoid integer underflow below

                y = frame[:self.y_size].reshape(self.height, self.width)
                u = frame[self.y_size:self.y_size + self.uv_size].reshape(self.uv_height, self.uv_width)
                v = frame[self.y_size + self.uv_size:].reshape(self.uv_height, self.uv_width)

                # Up-sample U and V to the size of Y (nearest neighbour)
                h_scale, w_scale = -(-self.height // self.uv_height), -(-self.width // self.uv_width)
                u = np.repeat(np.repeat(u, h_scale, axis=0), w_scale, axis=1)[:self.height, :self.width]
                v = np.repeat(np.repeat(v, h_scale, axis=0), w_scale, axis=1)[:self.height, :self.width]

                if self.full_range:
                    frames[i] = np.stack((y, u, v), axis=2) / max_value
                else:
                    y = (y - 16 * scale) / (219 * scale)
                    u = (u - 128 * scale) / (224 * scale) + 0.5
                    v = (v - 128 * scale) / (224 * scale) + 0.5
                    frames[i] = np.stack((y, u, v), axis=2)

        return frames

    def yuv_to_rgb(self, frames):
        """
        Converts YUV frames (as returned by `read_frames`) to RGB.

        Args:
            frames (numpy.ndarray): YUV frames of shape (T, H, W, 3) with values in [0, 1].

        Returns:
            numpy.ndarray: RGB frames of shape (T, H, W, 3) with values in [0, 1].
        """
        KR, KG, KB, CU, CV = COLOUR_MATRICES[self.resolution]
        y = frames[..., 0]
        u = frames[..., 1] - 0.5
        v = frames[..., 2] - 0.5

        r = y + CV * v
        b = y + CU * u
        g = (y - KR * r - KB * b) / KG

        return np.clip(np.stack([r, g, b], axis=-1), 0, 1)

    def get_batch(self, indices):
        """
        Reads the given frames as RGB, matching decord's `get_batch(indices).asnumpy()`.

        Args:
            indices (sequence of int): Frame indices to read.

        Returns:
            numpy.ndarray: uint8 RGB frames of shape (T, H, W, 3).
        """
        rgb = self.yuv_to_rgb(self.read_frames(indices))
        return np.round(rgb * 255).astype(np.uint8)
