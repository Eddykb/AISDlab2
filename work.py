from __future__ import annotations
import argparse
import functools
import json
import math
import shutil
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
try:
    import matplotlib.pyplot as plt
except Exception as exc:
    plt = None
    _MATPLOTLIB_IMPORT_ERROR = exc
else:
    _MATPLOTLIB_IMPORT_ERROR = None
ColorSpace = Literal['RGB', 'YCbCr', 'GRAY', 'BW']
ImageKind = Literal['color', 'grayscale', 'bw']
SamplingMode = Literal['420']
InterpolationMode = Literal['nearest', 'linear', 'bilinear', 'linear_spline']

@dataclass
class RawMetadata:
    width: int
    height: int
    channels: int
    kind: ImageKind
    color_space: ColorSpace
    dtype: str = 'uint8'
    extra: dict[str, object] = field(default_factory=dict)
    def to_dict(self):
        return asdict(self)
    @staticmethod
    def from_dict(data):
        return RawMetadata(**data)

@dataclass
class ImageData:
    array: np.ndarray
    color_space: ColorSpace
    kind: ImageKind
    @property
    def height(self):
        return int(self.array.shape[0])
    @property
    def width(self):
        return int(self.array.shape[1])
    @property
    def channels(self):
        if self.array.ndim == 2:
            return 1
        return int(self.array.shape[2])
    def metadata(self):
        return RawMetadata(
            width=self.width,
            height=self.height,
            channels=self.channels,
            kind=self.kind,
            color_space=self.color_space,
            dtype=str(self.array.dtype),
        )

@dataclass
class CodecConfig:
    quality: int = 75
    block_h: int = 8
    block_w: int = 8
    sampling: SamplingMode = '420'
    upsampling: InterpolationMode = 'bilinear'
    def validate(self):
        if not (1 <= self.quality <= 100):
            raise ValueError('Параметр качества (quality) должен быть в диапазоне [1, 100]')
        if self.block_h <= 0 or self.block_w <= 0:
            raise ValueError('Размер блока должен быть положительным')
        if self.sampling != '420':
            raise ValueError('Параметр sampling должен быть равен 420')
        if self.block_h != 8 or self.block_w != 8:
            raise ValueError('Компактный формат предполагает фиксированные блоки 8x8')

RAW_MAGIC = b'LLRAW1\x00'
def load_image(path, mode=None):
    img = Image.open(path)
    if mode is not None:
        img = img.convert(mode)
    elif img.mode not in {'L', '1', 'RGB'}:
        img = img.convert('RGB')
    arr = np.array(img)
    if arr.ndim == 2:
        kind = 'bw' if set(np.unique(arr).tolist()).issubset({0, 255}) else 'grayscale'
        color_space = 'BW' if kind == 'bw' else 'GRAY'
    else:
        kind = 'color'
        color_space = 'RGB'
    return ImageData(arr.astype(np.uint8), color_space=color_space, kind=kind)

def save_image(image, path):
    arr = np.clip(image.array, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def to_grayscale(image):
    pil = Image.fromarray(image.array)
    gray = np.array(pil.convert('L'), dtype=np.uint8)
    return ImageData(gray, color_space='GRAY', kind='grayscale')

def to_bw_no_dither(image):
    gray = to_grayscale(image)
    bw = np.rint(gray.array.astype(np.float64) / 255.0).astype(np.uint8) * 255
    return ImageData(bw.astype(np.uint8), color_space='BW', kind='bw')

def to_bw_dither(image):
    pil = Image.fromarray(image.array)
    bw = np.array(pil.convert(mode='1'), dtype=np.uint8) * 255
    return ImageData(bw.astype(np.uint8), color_space='BW', kind='bw')

def prepare_derived_images(image):
    gray = to_grayscale(image)
    return {
        'color': image,
        'gray': gray,
        'bw_no_dither': to_bw_no_dither(image),
        'bw_dither': to_bw_dither(image),
    }

def write_raw(image, path, extra=None):
    metadata = image.metadata()
    if extra:
        metadata.extra.update(extra)
    payload = image.array.tobytes(order='C')
    meta_bytes = json.dumps(metadata.to_dict(), ensure_ascii=False).encode('utf-8')
    with open(path, 'wb') as f:
        f.write(RAW_MAGIC)
        f.write(struct.pack('<I', len(meta_bytes)))
        f.write(meta_bytes)
        f.write(payload)

def read_raw(path):
    with open(path, 'rb') as f:
        magic = f.read(len(RAW_MAGIC))
        if magic != RAW_MAGIC:
            raise ValueError('Некорректная сигнатура (magic) raw-файла')
        meta_size = struct.unpack('<I', f.read(4))[0]
        meta = RawMetadata.from_dict(json.loads(f.read(meta_size).decode('utf-8')))
        payload = f.read()
    array = np.frombuffer(payload, dtype=np.dtype(meta.dtype))
    if meta.channels == 1:
        array = array.reshape(meta.height, meta.width)
    else:
        array = array.reshape(meta.height, meta.width, meta.channels)
    return ImageData(array.copy(), color_space=meta.color_space, kind=meta.kind), meta


def rgb_to_ycbcr(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Массив RGB должен иметь форму (H, W, 3)')
    rgb = rgb.astype(np.float64)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=2)

def ycbcr_to_rgb(ycbcr):
    if ycbcr.ndim != 3 or ycbcr.shape[2] != 3:
        raise ValueError('Массив YCbCr должен иметь форму (H, W, 3)')
    ycbcr = ycbcr.astype(np.float64)
    y = ycbcr[:, :, 0]
    cb = ycbcr[:, :, 1] - 128.0
    cr = ycbcr[:, :, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], axis=2), 0, 255)

def image_rgb_to_ycbcr(image):
    if image.color_space != 'RGB':
        raise ValueError('Изображение должно быть в цветовом пространстве RGB')
    return ImageData(rgb_to_ycbcr(image.array).astype(np.float64), color_space='YCbCr', kind=image.kind)

def image_ycbcr_to_rgb(image):
    if image.color_space != 'YCbCr':
        raise ValueError('Изображение должно быть в цветовом пространстве YCbCr')
    return ImageData(ycbcr_to_rgb(image.array).round().astype(np.uint8), color_space='RGB', kind='color')


def downsample_decimate_2x(channel):
    if channel.ndim != 2:
        raise ValueError('Функция даунсэмплинга ожидает двумерный канал')
    h, w = channel.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError('Размеры канала должны быть чётными для децимации x2')
    return channel[::2, ::2].copy()

def upsample_nearest_2x(channel):
    return np.repeat(np.repeat(channel, 2, axis=0), 2, axis=1)

def linear_interpolate(x1, x2, y1, y2, x):
    if x2 == x1:
        return float(y1)
    t = (x - x1) / (x2 - x1)
    return float((1.0 - t) * y1 + t * y2)

def linear_spline(xs, ys, x):
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    if xs_arr.ndim != 1 or ys_arr.ndim != 1 or xs_arr.size != ys_arr.size:
        raise ValueError('Массивы xs и ys должны быть одномерными и одинаковой длины')
    if xs_arr.size == 0:
        raise ValueError('Массивы xs и ys не должны быть пустыми')
    if xs_arr.size == 1:
        return float(ys_arr[0])
    if x <= xs_arr[0]:
        return float(ys_arr[0])
    if x >= xs_arr[-1]:
        return float(ys_arr[-1])
    idx = int(np.searchsorted(xs_arr, x, side='right')) - 1
    idx = max(0, min(idx, xs_arr.size - 2))
    return linear_interpolate(xs_arr[idx], xs_arr[idx + 1], ys_arr[idx], ys_arr[idx + 1], x)

def bilinear_interpolate(
    x1,
    x2,
    y1,
    y2,
    z11,
    z12,
    z21,
    z22,
    x,
    y,
):
    top = linear_interpolate(x1, x2, z11, z21, x)
    bottom = linear_interpolate(x1, x2, z12, z22, x)
    return linear_interpolate(y1, y2, top, bottom, y)

def linear_interpolate_1d(values, new_length):
    if values.ndim != 1:
        raise ValueError('Функция ожидает одномерный массив')
    if len(values) == new_length:
        return values.astype(np.float64).copy()
    if len(values) == 1:
        return np.full(new_length, values[0], dtype=np.float64)
    x_old = np.arange(len(values), dtype=np.float64)
    x_new = np.linspace(0.0, len(values) - 1, new_length)
    out = np.empty(new_length, dtype=np.float64)
    for i, x in enumerate(x_new):
        idx = int(np.floor(x))
        if idx >= len(values) - 1:
            out[i] = float(values[-1])
        else:
            out[i] = linear_interpolate(
                x_old[idx],
                x_old[idx + 1],
                float(values[idx]),
                float(values[idx + 1]),
                x,
            )
    return out

def linear_spline_interpolate_1d(values, new_length):
    if values.ndim != 1:
        raise ValueError('Функция ожидает одномерный массив')
    if len(values) == new_length:
        return values.astype(np.float64).copy()
    if len(values) == 1:
        return np.full(new_length, values[0], dtype=np.float64)
    xs = np.arange(len(values), dtype=np.float64)
    x_new = np.linspace(0.0, len(values) - 1, new_length)
    out = np.empty(new_length, dtype=np.float64)
    for i, x in enumerate(x_new):
        out[i] = linear_spline(xs, values.astype(np.float64), x)
    return out

def resize_axis_linear(array, new_size, axis):
    moved = np.moveaxis(array, axis, 0)
    out = np.empty((new_size,) + moved.shape[1:], dtype=np.float64)
    for idx in np.ndindex(moved.shape[1:]):
        out[(slice(None),) + idx] = linear_interpolate_1d(moved[(slice(None),) + idx], new_size)
    return np.moveaxis(out, 0, axis)

def resize_axis_linear_spline(array, new_size, axis):
    moved = np.moveaxis(array, axis, 0)
    out = np.empty((new_size,) + moved.shape[1:], dtype=np.float64)
    for idx in np.ndindex(moved.shape[1:]):
        out[(slice(None),) + idx] = linear_spline_interpolate_1d(moved[(slice(None),) + idx], new_size)
    return np.moveaxis(out, 0, axis)

def resize_linear(image, new_h, new_w):
    tmp = resize_axis_linear(image, new_h, axis=0)
    return resize_axis_linear(tmp, new_w, axis=1)

def resize_linear_spline(image, new_h, new_w):
    tmp = resize_axis_linear_spline(image, new_h, axis=0)
    return resize_axis_linear_spline(tmp, new_w, axis=1)

def bilinear_resize(image, new_h, new_w):
    if image.ndim != 2:
        raise ValueError('Функция ожидает двумерный массив')
    h, w = image.shape
    if h == new_h and w == new_w:
        return image.astype(np.float64).copy()
    y_scale = (h - 1) / max(new_h - 1, 1)
    x_scale = (w - 1) / max(new_w - 1, 1)
    out = np.empty((new_h, new_w), dtype=np.float64)
    for y in range(new_h):
        sy = y * y_scale
        y0 = int(np.floor(sy))
        y1 = min(y0 + 1, h - 1)
        for x in range(new_w):
            sx = x * x_scale
            x0 = int(np.floor(sx))
            x1 = min(x0 + 1, w - 1)
            out[y, x] = bilinear_interpolate(
                x0,
                x1,
                y0,
                y1,
                float(image[y0, x0]),
                float(image[y1, x0]),
                float(image[y0, x1]),
                float(image[y1, x1]),
                sx,
                sy,
            )
    return out

def upsample_with_mode(channel, out_h, out_w, mode='bilinear'):
    if mode == 'nearest':
        up = upsample_nearest_2x(channel)
        return up[:out_h, :out_w].astype(np.float64)
    if mode == 'linear':
        return resize_linear(channel, out_h, out_w)
    if mode == 'linear_spline':
        return resize_linear_spline(channel, out_h, out_w)
    if mode == 'bilinear':
        return bilinear_resize(channel, out_h, out_w)
    raise ValueError(f'Неизвестный режим апсэмплинга: {mode}')


MeanPadMode = str

def _pad_with_block_mean(channel, block_h, block_w):
    h, w = channel.shape
    pad_h = (block_h - h % block_h) % block_h
    pad_w = (block_w - w % block_w) % block_w
    if pad_h == 0 and pad_w == 0:
        return channel.copy(), (0, 0)
    out = np.zeros((h + pad_h, w + pad_w), dtype=channel.dtype)
    out[:h, :w] = channel
    for y0 in range(0, h + pad_h, block_h):
        for x0 in range(0, w + pad_w, block_w):
            y1 = min(y0 + block_h, h)
            x1 = min(x0 + block_w, w)
            existing = channel[y0:y1, x0:x1]
            if existing.size == 0:
                fill_value = 0.0
            else:
                fill_value = float(np.mean(existing, dtype=np.float64))
            out[y0:y0 + block_h, x0:x0 + block_w] = fill_value
            out[y0:y1, x0:x1] = existing
    return out, (pad_h, pad_w)

def pad_to_block_size(
    channel,
    block_h,
    block_w,
    mode='mean_block',
):
    if channel.ndim != 2:
        raise ValueError('Функция ожидает двумерный канал')
    h, w = channel.shape
    pad_h = (block_h - h % block_h) % block_h
    pad_w = (block_w - w % block_w) % block_w
    if pad_h == 0 and pad_w == 0:
        return channel.copy(), (0, 0)
    if mode == 'mean_block':
        return _pad_with_block_mean(channel, block_h, block_w)
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode=mode)
    return padded, (pad_h, pad_w)

def unpad(channel, original_h, original_w):
    return channel[:original_h, :original_w]

def split_into_blocks(channel, block_h, block_w):
    if channel.ndim != 2:
        raise ValueError('Функция ожидает двумерный канал')
    h, w = channel.shape
    if h % block_h != 0 or w % block_w != 0:
        raise ValueError('Канал должен быть заранее дополнен (padded) до кратности размеру блока')
    blocks = []
    for y in range(0, h, block_h):
        for x in range(0, w, block_w):
            blocks.append(channel[y:y + block_h, x:x + block_w].copy())
    return np.stack(blocks, axis=0)

def merge_blocks(blocks, out_h, out_w, block_h, block_w):
    blocks_per_row = out_w // block_w
    out = np.zeros((out_h, out_w), dtype=blocks.dtype)
    idx = 0
    for y in range(0, out_h, block_h):
        for x in range(0, out_w, block_w):
            out[y:y + block_h, x:x + block_w] = blocks[idx]
            idx += 1
    return out

def zigzag_indices(rows, cols):
    result: list[tuple[int, int]] = []
    for s in range(rows + cols - 1):
        if s % 2 == 0:
            r = min(s, rows - 1)
            c = s - r
            while r >= 0 and c < cols:
                result.append((r, c))
                r -= 1
                c += 1
        else:
            c = min(s, cols - 1)
            r = s - c
            while c >= 0 and r < rows:
                result.append((r, c))
                r += 1
                c -= 1
    return result

def zigzag_scan(block):
    idxs = zigzag_indices(*block.shape)
    return np.array([block[r, c] for r, c in idxs], dtype=block.dtype)

def zigzag_inverse(values, rows, cols):
    if values.size != rows * cols:
        raise ValueError('Длина значений (values) не соответствует требуемой форме выходного массива')
    out = np.zeros((rows, cols), dtype=values.dtype)
    for (r, c), v in zip(zigzag_indices(rows, cols), values):
        out[r, c] = v
    return out

def _alpha(index, size):
    return math.sqrt(1.0 / size) if index == 0 else math.sqrt(2.0 / size)

@functools.lru_cache(maxsize=None)
def dct_matrix(n):
    mat = np.zeros((n, n), dtype=np.float64)
    factor = np.pi / (2.0 * n)
    scale0 = np.sqrt(1.0 / n)
    scale = np.sqrt(2.0 / n)
    for k in range(n):
        alpha = scale0 if k == 0 else scale
        for i in range(n):
            mat[k, i] = alpha * np.cos((2 * i + 1) * k * factor)
    return mat

def dct2_naive(block):
    block = block.astype(np.float64)
    h, w = block.shape
    out = np.zeros((h, w), dtype=np.float64)
    for u in range(h):
        alpha_u = _alpha(u, h)
        for v in range(w):
            alpha_v = _alpha(v, w)
            total = 0.0
            for x in range(h):
                cos_x = math.cos(((2 * x + 1) * u * math.pi) / (2.0 * h))
                for y in range(w):
                    cos_y = math.cos(((2 * y + 1) * v * math.pi) / (2.0 * w))
                    total += block[x, y] * cos_x * cos_y
            out[u, v] = alpha_u * alpha_v * total
    return out

def idct2_naive(coeffs):
    coeffs = coeffs.astype(np.float64)
    h, w = coeffs.shape
    out = np.zeros((h, w), dtype=np.float64)
    for x in range(h):
        for y in range(w):
            total = 0.0
            for u in range(h):
                alpha_u = _alpha(u, h)
                cos_x = math.cos(((2 * x + 1) * u * math.pi) / (2.0 * h))
                for v in range(w):
                    alpha_v = _alpha(v, w)
                    cos_y = math.cos(((2 * y + 1) * v * math.pi) / (2.0 * w))
                    total += alpha_u * alpha_v * coeffs[u, v] * cos_x * cos_y
            out[x, y] = total
    return out

def dct2_naive_8x8(block):
    if block.shape != (8, 8):
        raise ValueError('Функция ожидает блок 8x8')
    return dct2_naive(block)

def idct2_naive_8x8(coeffs):
    if coeffs.shape != (8, 8):
        raise ValueError('Функция ожидает блок 8x8')
    return idct2_naive(coeffs)

def dct2_matrix(block):
    block = block.astype(np.float64)
    h, w = block.shape
    mh = dct_matrix(h)
    mw = dct_matrix(w)
    return mh @ block @ mw.T

def idct2_matrix(coeffs):
    coeffs = coeffs.astype(np.float64)
    h, w = coeffs.shape
    mh = dct_matrix(h)
    mw = dct_matrix(w)
    return mh.T @ coeffs @ mw

dct2 = dct2_matrix
idct2 = idct2_matrix

def apply_dct_to_blocks(blocks, level_shift=True, method='matrix'):
    out = []
    for block in blocks:
        shifted = block.astype(np.float64) - 128.0 if level_shift else block.astype(np.float64)
        if method == 'matrix':
            out.append(dct2_matrix(shifted))
        elif method == 'naive':
            out.append(dct2_naive(shifted))
        else:
            raise ValueError(f'Неизвестный метод DCT: {method}')
    return np.stack(out, axis=0)

def apply_idct_to_blocks(blocks, level_shift=True, method='matrix'):
    out = []
    for block in blocks:
        if method == 'matrix':
            restored = idct2_matrix(block)
        elif method == 'naive':
            restored = idct2_naive(block)
        else:
            raise ValueError(f'Неизвестный метод IDCT: {method}')
        if level_shift:
            restored = restored + 128.0
        out.append(restored)
    return np.stack(out, axis=0)



LUMINANCE_Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.int32)

CHROMINANCE_Q = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.int32)


def resize_quant_table(table, shape):
    th, tw = table.shape
    h, w = shape
    if (th, tw) == shape:
        return table.copy()
    out = np.empty(shape, dtype=np.int32)
    for y in range(h):
        sy = min(round(y * (th - 1) / max(h - 1, 1)), th - 1)
        for x in range(w):
            sx = min(round(x * (tw - 1) / max(w - 1, 1)), tw - 1)
            out[y, x] = int(table[sy, sx])
    return out

def quality_scale(quality):
    if not (1 <= quality <= 100):
        raise ValueError('Параметр качества (quality) должен быть в диапазоне [1, 100]')
    if quality < 50:
        return int(round(5000 / quality))
    return int(round(200 - 2 * quality))

def adapt_quantization_table(base_table, quality, out_shape=None):
    table = base_table if out_shape is None else resize_quant_table(base_table, out_shape)
    s = quality_scale(quality)
    scaled = np.floor((table.astype(np.float64) * s + 50) / 100).astype(np.int32)
    return np.clip(scaled, 1, 255)

def quantize(blocks, qtable):
    return np.round(blocks / qtable).astype(np.int32)

def dequantize(blocks, qtable):
    return blocks.astype(np.float64) * qtable.astype(np.float64)

class BitWriter:
    def __init__(self):
        self._data = bytearray()
        self._current_byte = 0
        self._bits_in_current_byte = 0
        self._bit_length = 0
    def write_bits(self, bits):
        if any(b not in '01' for b in bits):
            raise ValueError('Строка bits должна содержать только 0 и 1')
        for bit in bits:
            self._current_byte = (self._current_byte << 1) | (1 if bit == '1' else 0)
            self._bits_in_current_byte += 1
            self._bit_length += 1
            if self._bits_in_current_byte == 8:
                self._data.append(self._current_byte)
                self._current_byte = 0
                self._bits_in_current_byte = 0

    def write_int(self, value, length):
        if length < 0:
            raise ValueError('Параметр length (длины) должен быть неотрицательным')
        self.write_bits(format(value, f'0{length}b'))

    def bit_length(self):
        return self._bit_length

    def to_bitstring(self):
        chunks = [format(byte, '08b') for byte in self._data]
        if self._bits_in_current_byte:
            chunks.append(format(self._current_byte, f'0{self._bits_in_current_byte}b'))
        return ''.join(chunks)

    def to_bytes(self):
        padding = (8 - self._bits_in_current_byte) % 8
        data = bytearray(self._data)
        if self._bits_in_current_byte:
            data.append(self._current_byte << padding)
        return bytes([padding]) + bytes(data)

class BitReader:
    def __init__(self, payload):
        if not payload:
            raise ValueError('Пустой битовый payload')
        padding = payload[0]
        if padding < 0 or padding > 7:
            raise ValueError('Некорректное битовое дополнение (bit padding) в payload')
        self._data = payload[1:]
        self._total_bits = len(self._data) * 8 - padding
        self._pos = 0

    def _read_single_bit_value(self):
        if self._pos >= self._total_bits:
            raise EOFError('В потоке недостаточно бит')
        byte_index = self._pos // 8
        bit_index = 7 - (self._pos % 8)
        bit = (self._data[byte_index] >> bit_index) & 1
        self._pos += 1
        return bit

    def read_bits(self, length):
        if length < 0:
            raise ValueError('Параметр length (длины) должен быть неотрицательным')
        if self._pos + length > self._total_bits:
            raise EOFError('В потоке недостаточно бит')
        out = []
        for _ in range(length):
            out.append('1' if self._read_single_bit_value() else '0')
        return ''.join(out)

    def read_bit(self):
        return '1' if self._read_single_bit_value() else '0'
    def read_bit_value(self):
        return self._read_single_bit_value()
    def remaining(self):
        return self._total_bits - self._pos


@dataclass(frozen=True)
class HuffmanTable:
    counts: tuple[int, ...]  #16 значений (values), по одному для каждой длины кода от 1 до 16
    values: tuple[int, ...]
    def build_encode_map(self):
        code = 0
        encode: dict[int, str] = {}
        idx = 0
        for bit_length, count in enumerate(self.counts, start=1):
            for _ in range(count):
                symbol = self.values[idx]
                encode[symbol] = format(code, f'0{bit_length}b')
                code += 1
                idx += 1
            code <<= 1
        return encode

    def build_decode_map(self):
        code = 0
        decode: dict[tuple[int, int], int] = {}
        idx = 0
        for bit_length, count in enumerate(self.counts, start=1):
            for _ in range(count):
                symbol = self.values[idx]
                decode[(bit_length, code)] = symbol
                code += 1
                idx += 1
            code <<= 1
        return decode

STD_DC_LUMA = HuffmanTable(
    counts=(0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0),
    values=tuple(range(12)),
)

STD_DC_CHROMA = HuffmanTable(
    counts=(0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0),
    values=tuple(range(12)),
)

STD_AC_LUMA = HuffmanTable(
    counts=(0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125),
    values=(
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41,
        0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91,
        0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24,
        0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A,
        0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38,
        0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53,
        0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66,
        0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
        0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
        0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
        0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9,
        0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
        0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ),
)

STD_AC_CHROMA = HuffmanTable(
    counts=(0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119),
    values=(
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12,
        0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14,
        0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15,
        0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17,
        0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A,
        0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65,
        0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
        0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A,
        0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3,
        0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5,
        0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7,
        0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9,
        0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
        0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ),
)

def magnitude_category(value):
    if value == 0:
        return 0
    return int(math.floor(math.log2(abs(value))) + 1)

def amplitude_bits(value):
    size = magnitude_category(value)
    if size == 0:
        return ''
    if value >= 0:
        return format(value, f'0{size}b')
    encoded = (1 << size) - 1 + value
    return format(encoded, f'0{size}b')

def decode_amplitude(bits):
    if not bits:
        return 0
    size = len(bits)
    value = int(bits, 2)
    if bits[0] == '1':
        return value
    return value - ((1 << size) - 1)

def dc_diff_encode(dc_values):
    out: list[int] = []
    prev = 0
    for value in dc_values:
        out.append(value - prev)
        prev = value
    return out

def dc_diff_decode(dc_diffs):
    out: list[int] = []
    acc = 0
    for diff in dc_diffs:
        acc += diff
        out.append(acc)
    return out

def rle_ac_encode(ac_values):
    if len(ac_values) == 0:
        return [(0, 0)]
    out: list[tuple[int, int]] = []
    zero_run = 0
    for value in ac_values:
        if value == 0:
            zero_run += 1
            if zero_run == 16:
                out.append((15, 0))
                zero_run = 0
            continue
        out.append((zero_run, value))
        zero_run = 0
    if zero_run > 0:
        out.append((0, 0))
    return out

def rle_ac_decode(symbols, expected_length=63):
    out: list[int] = []
    for run, value in symbols:
        if run == 0 and value == 0:
            out.extend([0] * (expected_length - len(out)))
            break
        if run == 15 and value == 0:
            out.extend([0] * 16)
            continue
        out.extend([0] * run)
        out.append(value)
    if len(out) < expected_length:
        out.extend([0] * (expected_length - len(out)))
    if len(out) != expected_length:
        raise ValueError('Длина декодированной AC-последовательности не соответствует ожидаемой')
    return out

@functools.lru_cache(maxsize=None)
def _cached_huffman_encode_map(table):
    return table.build_encode_map()

@functools.lru_cache(maxsize=None)
def _cached_huffman_decode_map(table):
    return table.build_decode_map()

def _decode_huffman_symbol(reader, decode_map):
    code = 0
    for bit_length in range(1, 17):
        code = (code << 1) | reader.read_bit_value()
        key = (bit_length, code)
        if key in decode_map:
            return decode_map[key]
    raise ValueError('Некорректный символ Хаффмана')

def encode_block(
    writer,
    coeffs,
    dc_table,
    ac_table,
    dc_encode=None,
    ac_encode=None,
):
    if len(coeffs) < 1:
        raise ValueError('Список coeffs не должен быть пустым')
    dc_encode = _cached_huffman_encode_map(dc_table) if dc_encode is None else dc_encode
    ac_encode = _cached_huffman_encode_map(ac_table) if ac_encode is None else ac_encode
    dc = coeffs[0]
    dc_size = magnitude_category(dc)
    writer.write_bits(dc_encode[dc_size])
    writer.write_bits(amplitude_bits(dc))
    ac_pairs = rle_ac_encode(coeffs[1:])
    for run, value in ac_pairs:
        if run == 0 and value == 0:
            writer.write_bits(ac_encode[0x00])
            break
        if run == 15 and value == 0:
            writer.write_bits(ac_encode[0xF0])
            continue
        size = magnitude_category(value)
        symbol = (run << 4) | size
        writer.write_bits(ac_encode[symbol])
        writer.write_bits(amplitude_bits(value))

def decode_block(
    reader,
    dc_table,
    ac_table,
    block_length=64,
    dc_decode=None,
    ac_decode=None,
):
    dc_decode = _cached_huffman_decode_map(dc_table) if dc_decode is None else dc_decode
    ac_decode = _cached_huffman_decode_map(ac_table) if ac_decode is None else ac_decode
    dc_size = _decode_huffman_symbol(reader, dc_decode)
    dc_bits = reader.read_bits(dc_size) if dc_size else ''
    dc_value = decode_amplitude(dc_bits)
    coeffs = [dc_value]
    ac_pairs: list[tuple[int, int]] = []
    filled = 0
    target_ac = block_length - 1
    while filled < target_ac:
        symbol = _decode_huffman_symbol(reader, ac_decode)
        if symbol == 0x00:
            ac_pairs.append((0, 0))
            break
        if symbol == 0xF0:
            ac_pairs.append((15, 0))
            filled += 16
            continue
        run = (symbol >> 4) & 0x0F
        size = symbol & 0x0F
        bits = reader.read_bits(size) if size else ''
        value = decode_amplitude(bits)
        ac_pairs.append((run, value))
        filled += run + 1
    coeffs.extend(rle_ac_decode(ac_pairs, expected_length=block_length - 1))
    if len(coeffs) != block_length:
        raise ValueError('Длина декодированного блока не совпадает с ожидаемой')
    return coeffs

#Бинарный заголовок оставляет только поля, которые необходимы декодеру: формат, версию, quality, исходные ширину/высоту и размеры Y/Cb/Cr; остальные параметры фиксированы логикой
LLC_MAGIC = b'LLC1'
LLC_VERSION = 1
LLC_HEADER_FMT = '<4sBBIIIII'
LLC_HEADER_SIZE = struct.calcsize(LLC_HEADER_FMT)
@dataclass
class LLCFileData:
    quality: int
    width: int
    height: int
    y_bytes: bytes
    cb_bytes: bytes
    cr_bytes: bytes

def write_llc(
    path,
    quality,
    width,
    height,
    y_bytes,
    cb_bytes=b'',
    cr_bytes=b'',
):
    if not (1 <= int(quality) <= 100):
        raise ValueError(f'Параметр качества (quality) должен быть в диапазоне 1..100, а получено: {quality}')
    if width <= 0 or height <= 0:
        raise ValueError(f'Параметры width и height должны быть положительными, а получено: {width}x{height}')
    y_bytes = bytes(y_bytes)
    cb_bytes = bytes(cb_bytes)
    cr_bytes = bytes(cr_bytes)
    header = struct.pack(
        LLC_HEADER_FMT,
        LLC_MAGIC,
        LLC_VERSION,
        int(quality),
        int(width),
        int(height),
        len(y_bytes),
        len(cb_bytes),
        len(cr_bytes),
    )
    with open(path, 'wb') as f:
        f.write(header)
        f.write(y_bytes)
        f.write(cb_bytes)
        f.write(cr_bytes)

def read_llc(path):
    file_path = Path(path)
    file_size = file_path.stat().st_size
    if file_size < LLC_HEADER_SIZE:
        raise ValueError(f"Файл '{file_path}' слишком мал, чтобы содержать корректный заголовок файла")
    with open(file_path, 'rb') as f:
        header_bytes = f.read(LLC_HEADER_SIZE)
        if len(header_bytes) != LLC_HEADER_SIZE:
            raise ValueError('Не удалось полностью прочитать заголовок файла')
        magic, version, quality, width, height, y_size, cb_size, cr_size = struct.unpack(
            LLC_HEADER_FMT,
            header_bytes,
        )
        if magic != LLC_MAGIC:
            raise ValueError(f'Некорректная сигнатура (magic): ожидалось {LLC_MAGIC!r}, а получено {magic!r}')
        if version != LLC_VERSION:
            raise ValueError(f'Неподдерживаемая версия: ожидалось {LLC_VERSION}, а получено {version}')
        if not (1 <= quality <= 100):
            raise ValueError(f'Некорректное значение quality в файле: {quality}')
        if width <= 0 or height <= 0:
            raise ValueError(f'Некорректный размер изображения в файле: {width}x{height}')
        payload_size = y_size + cb_size + cr_size
        expected_file_size = LLC_HEADER_SIZE + payload_size
        if expected_file_size != file_size:
            raise ValueError(
                f'Размер сжатого файла не совпадает с ожидаемым: ожидалось {expected_file_size} байт, а получено {file_size}'
            )
        y_bytes = f.read(y_size)
        cb_bytes = f.read(cb_size)
        cr_bytes = f.read(cr_size)
        if len(y_bytes) != y_size:
            raise ValueError('Неожиданный конец файла при чтении секции Y')
        if len(cb_bytes) != cb_size:
            raise ValueError('Неожиданный конец файла при чтении секции Cb')
        if len(cr_bytes) != cr_size:
            raise ValueError('Неожиданный конец файла при чтении секции Cr')
    return LLCFileData(
        quality=quality,
        width=width,
        height=height,
        y_bytes=y_bytes,
        cb_bytes=cb_bytes,
        cr_bytes=cr_bytes,
    )

class LossyCodec:
    def __init__(self, config=None):
        self.config = config or CodecConfig()
        self.config.validate()
    def encode_file(self, input_image, output_file):
        image = load_image(input_image)
        self.encode(image, output_file)

    def decode_file(self, input_file, output_image):
        #Сохраняю результат через функцию save_image из этого же файла
        image = self.decode(input_file)
        save_image(image, output_image)
        return image

    def encode(self, image, output_file):
        components = self._prepare_components(image)
        component_payloads: dict[str, bytes] = {}
        for name, channel in components.items():
            qbase = LUMINANCE_Q if name == 'Y' else CHROMINANCE_Q
            qtable = adapt_quantization_table(
                qbase,
                self.config.quality,
                out_shape=(self.config.block_h, self.config.block_w),
            )
            padded, _pad = pad_to_block_size(
                channel,
                self.config.block_h,
                self.config.block_w,
                mode='mean_block',
            )
            blocks = split_into_blocks(padded, self.config.block_h, self.config.block_w)
            dct_blocks = apply_dct_to_blocks(blocks)
            q_blocks = quantize(dct_blocks, qtable)
            vectors = [zigzag_scan(block).astype(int).tolist() for block in q_blocks]
            dc_values = [vec[0] for vec in vectors]
            dc_diffs = dc_diff_encode(dc_values)
            for vec, dc_diff in zip(vectors, dc_diffs):
                vec[0] = dc_diff
            writer = BitWriter()
            dc_table = STD_DC_LUMA if name == 'Y' else STD_DC_CHROMA
            ac_table = STD_AC_LUMA if name == 'Y' else STD_AC_CHROMA
            dc_encode = _cached_huffman_encode_map(dc_table)
            ac_encode = _cached_huffman_encode_map(ac_table)
            block_len = self.config.block_h * self.config.block_w
            for vec in vectors:
                encode_block(writer, vec[:block_len], dc_table, ac_table, dc_encode=dc_encode, ac_encode=ac_encode)
            component_payloads[name] = writer.to_bytes()
        write_llc(
            output_file,
            quality=self.config.quality,
            width=image.width,
            height=image.height,
            y_bytes=component_payloads.get('Y', b''),
            cb_bytes=component_payloads.get('Cb', b''),
            cr_bytes=component_payloads.get('Cr', b''),
        )

    def decode(self, input_file):
        llc = read_llc(input_file)
        component_shapes = self._derive_component_shapes(llc.width, llc.height, llc.cb_bytes, llc.cr_bytes)
        payloads = {
            'Y': llc.y_bytes,
            'Cb': llc.cb_bytes,
            'Cr': llc.cr_bytes,
        }
        decoded_components: dict[str, np.ndarray] = {}
        block_h = self.config.block_h
        block_w = self.config.block_w
        for name, (original_shape, padded_shape) in component_shapes.items():
            reader = BitReader(payloads[name])
            dc_table = STD_DC_LUMA if name == 'Y' else STD_DC_CHROMA
            ac_table = STD_AC_LUMA if name == 'Y' else STD_AC_CHROMA
            dc_decode = _cached_huffman_decode_map(dc_table)
            ac_decode = _cached_huffman_decode_map(ac_table)
            qbase = LUMINANCE_Q if name == 'Y' else CHROMINANCE_Q
            qtable = adapt_quantization_table(qbase, llc.quality, out_shape=(block_h, block_w))
            block_count = (padded_shape[0] // block_h) * (padded_shape[1] // block_w)
            block_len = block_h * block_w
            vectors: list[list[int]] = []
            for _ in range(block_count):
                vectors.append(
                    decode_block(
                        reader,
                        dc_table,
                        ac_table,
                        block_length=block_len,
                        dc_decode=dc_decode,
                        ac_decode=ac_decode,
                    )
                )
            dc_diffs = [vec[0] for vec in vectors]
            dc_values = dc_diff_decode(dc_diffs)
            for vec, dc_value in zip(vectors, dc_values):
                vec[0] = dc_value
            quantized_blocks = np.stack(
                [zigzag_inverse(np.array(vec, dtype=np.int32), block_h, block_w) for vec in vectors],
                axis=0,
            )
            deq = dequantize(quantized_blocks, qtable)
            restored = apply_idct_to_blocks(deq)
            merged = merge_blocks(restored, padded_shape[0], padded_shape[1], block_h, block_w)
            decoded_components[name] = unpad(merged, original_shape[0], original_shape[1])
        is_color = 'Cb' in decoded_components and 'Cr' in decoded_components
        return self._rebuild_image(decoded_components, is_color=is_color)

    def _prepare_components(self, image):
        if image.color_space == 'RGB':
            ycbcr_img = image_rgb_to_ycbcr(image)
            ycbcr = ycbcr_img.array
            y = ycbcr[:, :, 0]
            cb = ycbcr[:, :, 1]
            cr = ycbcr[:, :, 2]
            cb_ds = downsample_decimate_2x(cb)
            cr_ds = downsample_decimate_2x(cr)
            return {'Y': y, 'Cb': cb_ds, 'Cr': cr_ds}
        if image.color_space in {'GRAY', 'BW'}:
            return {'Y': image.array.astype(np.float64)}
        if image.color_space == 'YCbCr':
            y = image.array[:, :, 0]
            cb = image.array[:, :, 1]
            cr = image.array[:, :, 2]
            cb_ds = downsample_decimate_2x(cb)
            cr_ds = downsample_decimate_2x(cr)
            return {'Y': y, 'Cb': cb_ds, 'Cr': cr_ds}
        raise ValueError(f'Неподдерживаемое цветовое пространство: {image.color_space}')

    def _rebuild_image(self, components, is_color):
        if not is_color:
            arr = np.clip(np.round(components['Y']), 0, 255).astype(np.uint8)
            unique_values = set(np.unique(arr).tolist())
            if unique_values.issubset({0, 255}):
                return ImageData(arr, color_space='BW', kind='bw')
            return ImageData(arr, color_space='GRAY', kind='grayscale')
        y = components['Y']
        cb = components['Cb']
        cr = components['Cr']
        target_h, target_w = y.shape
        if cb.shape != y.shape:
            cb = upsample_with_mode(cb, target_h, target_w, self.config.upsampling)
        if cr.shape != y.shape:
            cr = upsample_with_mode(cr, target_h, target_w, self.config.upsampling)
        ycbcr = np.stack([y, cb, cr], axis=2)
        rgb = image_ycbcr_to_rgb(ImageData(ycbcr, color_space='YCbCr', kind='color'))
        return rgb

    @staticmethod
    def _padded_shape(shape, block_h, block_w):
        h, w = shape
        padded_h = ((h + block_h - 1) // block_h) * block_h
        padded_w = ((w + block_w - 1) // block_w) * block_w
        return padded_h, padded_w
    def _derive_component_shapes(
        self,
        width,
        height,
        cb_bytes,
        cr_bytes,
):
        shapes: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
        y_shape = (height, width)
        shapes['Y'] = (y_shape, self._padded_shape(y_shape, self.config.block_h, self.config.block_w))
        has_chroma = len(cb_bytes) > 0 or len(cr_bytes) > 0
        if not has_chroma:
            return shapes
        if len(cb_bytes) == 0 or len(cr_bytes) == 0:
            raise ValueError('Некорректный файл: обе хрома-секции должны или присутствовать, или отсутствовать одновременно')
        if height % 2 != 0 or width % 2 != 0:
            raise ValueError('Цветной режим компактного файла ожидает чётные размеры изображения')
        c_shape = (height // 2, width // 2)
        c_padded = self._padded_shape(c_shape, self.config.block_h, self.config.block_w)
        shapes['Cb'] = (c_shape, c_padded)
        shapes['Cr'] = (c_shape, c_padded)
        return shapes
__all__ = [
    'ImageData',
    'RawMetadata',
    'CodecConfig',
    'LossyCodec',
]

SUPPORTED_EXTENSIONS = {'.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff'}
def dataset_parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            'Подготовка набора тестовых данных'
        )
    )
    parser.add_argument('--lena', required=True, help='Путь к Lena.png (512x512).')
    parser.add_argument(
        '--color',
        required=True,
        help='Путь ко второму цветному изображению, размером не менее 512x512',
    )
    parser.add_argument('--out-dir', default='prepared_lab_dataset', help='Куда сохранить набор данных')
    parser.add_argument(
        '--color-name',
        default='color_source',
        help='Имя для второго цветного изображения и производных файлов',
    )
    return parser.parse_args(argv)

def ensure_image_constraints(path, require_exact_512=False):
    image = load_image(path)
    if image.channels != 3:
        raise ValueError(f'Ожидалось цветное изображение, но получен файл: {path}')
    if require_exact_512 and (image.width != 512 or image.height != 512):
        raise ValueError(f'Lena должна быть 512x512, а здесь {image.width}x{image.height}')
    if not require_exact_512 and (image.width < 512 or image.height < 512):
        raise ValueError(f'Цветное изображение должно быть не менее 512x512, а здесь {image.width}x{image.height}')
    return image

def save_image_and_raw(image, image_path, raw_path):
    save_image(image, image_path)
    write_raw(image, raw_path)

def prepare_lab_dataset_main(argv=None):
    args = dataset_parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lena_path = Path(args.lena)
    color_path = Path(args.color)
    if lena_path.suffix.lower() not in SUPPORTED_EXTENSIONS or color_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError('Для подготовки набора ожидаются обычные графические форматы: PNG/JPG/BMP!')
    lena = ensure_image_constraints(lena_path, require_exact_512=True)
    color = ensure_image_constraints(color_path, require_exact_512=False)
    lena_copy_path = out_dir / 'Lena.png'
    shutil.copy2(lena_path, lena_copy_path)
    lena_raw_path = out_dir / 'Lena.llraw'
    write_raw(lena, lena_raw_path)
    color_base_name = args.color_name
    color_copy_path = out_dir / f'{color_base_name}{color_path.suffix.lower()}'
    shutil.copy2(color_path, color_copy_path)
    color_raw_path = out_dir / f'{color_base_name}.llraw'
    write_raw(color, color_raw_path)
    derived = prepare_derived_images(color)
    derived_to_save = {
        'gray': (out_dir / f'{color_base_name}_gray.png', out_dir / f'{color_base_name}_gray.llraw'),
        'bw_no_dither': (
            out_dir / f'{color_base_name}_bw_no_dither.png',
            out_dir / f'{color_base_name}_bw_no_dither.llraw',
        ),
        'bw_dither': (
            out_dir / f'{color_base_name}_bw_dither.png',
            out_dir / f'{color_base_name}_bw_dither.llraw',
        ),
    }
    for key, (image_file, raw_file) in derived_to_save.items():
        image = derived[key]
        save_image_and_raw(image, image_file, raw_file)
    print(f'Набор подготовленных тестовых данных: {out_dir.resolve()}')
    return 0

def sweep_parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            'Прогоны lossy_lab по разным значениям коэффициента качества с сохранением сжатых файлов, восстановленных изображений и графиков...'
        )
    )
    parser.add_argument(
        'inputs',
        nargs='+',
        help='Один или несколько входных файлов изображений',
    )
    parser.add_argument(
        '--out-dir',
        default='batch_runs',
        help='Директория для результатов прогонов',
    )
    parser.add_argument(
        '--qualities',
        type=int,
        nargs='*',
        help='Явный список quality; например: --qualities 10 20 30 40 50',
    )
    parser.add_argument('--q-start', type=int, default=10, help='Начальное значение quality при диапазоне')
    parser.add_argument('--q-stop', type=int, default=100, help='Конечное значение quality при диапазоне')
    parser.add_argument('--q-step', type=int, default=10, help='Шаг quality при диапазоне')
    parser.add_argument('--sampling', choices=['420'], default='420', help='...')
    parser.add_argument(
        '--upsampling',
        choices=['nearest', 'linear', 'linear_spline', 'bilinear'],
        default='bilinear',
        help='Режим восстановления компонент Cb/Cr',
    )
    parser.add_argument('--block-h', type=int, default=8, help='Высота блока DCT.')
    parser.add_argument('--block-w', type=int, default=8, help='Ширина блока DCT.')
    parser.add_argument(
        '--save-difference',
        action='store_true',
        help='Сохранять разницы между оригиналом и декодированным изображением',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Перезаписывать уже имеющиеся результаты прогонов по quality',
    )
    return parser.parse_args(argv)

def resolve_qualities(args):
    if args.qualities:
        values = args.qualities
    else:
        if args.q_step <= 0:
            raise ValueError('--q-step должен быть положительным')
        values = list(range(args.q_start, args.q_stop + 1, args.q_step))

    normalized = sorted({int(q) for q in values})
    invalid = [q for q in normalized if q < 1 or q > 100]
    if invalid:
        raise ValueError(f'Параметры коэффициента качества quality должны быть в диапазоне [1, 100], получено: {invalid}')
    if not normalized:
        raise ValueError('Список quality пуст')
    return normalized

def sanitize_stem(path):
    safe = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in path.stem)
    return safe or 'image'

def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)

def max_abs_error(original, restored):
    diff = np.abs(original.astype(np.int16) - restored.astype(np.int16))
    return int(diff.max())

def raw_size_formula_details(image):
    #Возвращает raw-размер, для типичных входов formula_size_bytes и array_nbytes должны совпадать
    bytes_per_sample = int(image.array.dtype.itemsize)
    channels = int(image.channels)
    formula_size = int(image.width * image.height * channels * bytes_per_sample)
    array_nbytes = int(image.array.nbytes)
    return {
        'raw_channels': channels,
        'raw_bytes_per_sample': bytes_per_sample,
        'raw_size_formula': 'width * height * channels * bytes_per_sample',
        'raw_size_formula_substitution': (
            f'{image.width} * {image.height} * {channels} * {bytes_per_sample}'
        ),
        'raw_size_formula_bytes': formula_size,
        'raw_size_array_nbytes': array_nbytes,
        'raw_size_formula_matches_array_nbytes': formula_size == array_nbytes,
    }
def maybe_save_difference(original, restored, path):
    if original.array.shape != restored.array.shape:
        raise ValueError('Для разниц формы массивов должны совпадать')
    diff = np.abs(original.array.astype(np.int16) - restored.array.astype(np.int16)).astype(np.uint8)
    save_image(ImageData(diff, color_space=original.color_space, kind=original.kind), path)

def plot_size_graph(path, rows, title):
    if plt is None:
        raise RuntimeError(
            'matplotlib не удалось импортировать. '
            f'Ошибка: {_MATPLOTLIB_IMPORT_ERROR!r}'
        )
    qualities = [int(row['quality']) for row in rows]
    sizes = [int(row['compressed_size_bytes']) for row in rows]
    ensure_parent(path)
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(qualities, sizes, marker='o')
    ax.set_title(title)
    ax.set_xlabel('Коэффициент качества')
    ax.set_ylabel('Размер сжатого файла, байт')
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def collect_input_files(inputs):
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            for child in sorted(path.rglob('*')):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    paths.append(child)
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f'Не найден входной путь: {path}')
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    if not unique:
        raise ValueError('Не найдено ни одного изображения для обработки')
    return unique

def finalize_image_results(image_dir, image_name, rows):
    if not rows:
        return
    plot_size_graph(
        image_dir / f'{image_name}_size_and_quality.png',
        rows,
        title=f'{image_name}: размер сжатого файла от коэффициента качества',
    )

def run_for_image(
    input_path,
    out_dir,
    qualities,
    sampling,
    upsampling,
    block_h,
    block_w,
    save_difference,
    overwrite,
):
    image = load_image(input_path)
    image_name = sanitize_stem(input_path)
    image_dir = out_dir / image_name
    image_dir.mkdir(parents=True, exist_ok=True)
    original_size = input_path.stat().st_size
    raw_details = raw_size_formula_details(image)
    original_raw_size = int(raw_details['raw_size_array_nbytes'])
    pixel_count = image.height * image.width
    if sampling == '420' and image.color_space == 'RGB' and ((image.height % 2) or (image.width % 2)):
        raise ValueError(
            f'Размеры RGB-изображения должны быть чётными, '
            f'а здесь {image.width}x{image.height}'
        )

    rows = []
    for quality in qualities:
        run_dir = image_dir / f'q_{quality:03d}'
        run_dir.mkdir(parents=True, exist_ok=True)
        compressed_path = run_dir / f'{image_name}_q{quality:03d}.llc'
        restored_path = run_dir / f'{image_name}_q{quality:03d}_restored.png'
        diff_path = run_dir / f'{image_name}_q{quality:03d}_diff.png'
        if not overwrite and compressed_path.exists() and restored_path.exists():
            restored = load_image(restored_path)
        else:
            config = CodecConfig(
                quality=quality,
                block_h=block_h,
                block_w=block_w,
                sampling=sampling,
                upsampling=upsampling,
            )
            codec = LossyCodec(config)
            codec.encode_file(input_path, compressed_path)
            restored = codec.decode_file(compressed_path, restored_path)
            if save_difference:
                maybe_save_difference(image, restored, diff_path)
        compressed_size = compressed_path.stat().st_size
        restored_size = restored_path.stat().st_size
        row = {
            'image_name': image_name,
            'input_path': str(input_path),
            'quality': quality,
            'sampling': sampling,
            'upsampling': upsampling,
            'block_h': block_h,
            'block_w': block_w,
            'width': image.width,
            'height': image.height,
            'color_space': image.color_space,
            'original_size_bytes': original_size,
            'raw_size_bytes': original_raw_size,
            'raw_channels': raw_details['raw_channels'],
            'raw_bytes_per_sample': raw_details['raw_bytes_per_sample'],
            'raw_size_formula': raw_details['raw_size_formula'],
            'raw_size_formula_substitution': raw_details['raw_size_formula_substitution'],
            'raw_size_formula_bytes': raw_details['raw_size_formula_bytes'],
            'raw_size_array_nbytes': raw_details['raw_size_array_nbytes'],
            'raw_size_formula_matches_array_nbytes': raw_details['raw_size_formula_matches_array_nbytes'],
            'compressed_size_bytes': compressed_size,
            'restored_png_size_bytes': restored_size,
            'compression_ratio_input_over_llc': round(original_size / compressed_size, 6),
            'compression_ratio_raw_over_llc': round(original_raw_size / compressed_size, 6),
            'bits_per_pixel_llc': round((compressed_size * 8.0) / pixel_count, 6),
            'max_abs_error': max_abs_error(image.array, restored.array),
            'compressed_file': str(compressed_path),
            'restored_file': str(restored_path),
            'diff_file': str(diff_path) if save_difference else '',
        }
        rows.append(row)
    rows.sort(key=lambda item: int(item['quality']))
    finalize_image_results(image_dir=image_dir, image_name=image_name, rows=rows)
    return rows

def quality_sweep_main(argv=None):
    args = sweep_parse_args(argv)
    try:
        qualities = resolve_qualities(args)
        input_files = collect_input_files(args.inputs)
    except Exception as exc:
        print(f'Ошибка! {exc}', file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed: list[tuple[str, str]] = []
    print(f'Найдено изображений: {len(input_files)}')
    print(f'Значения параметра качества quality: {qualities}')
    print(f'Результаты будут сохранены в: {out_dir.resolve()}')
    for input_path in input_files:
        print(f'\nОбработка: {input_path}')
        try:
            rows = run_for_image(
                input_path=input_path,
                out_dir=out_dir,
                qualities=qualities,
                sampling=args.sampling,
                upsampling=args.upsampling,
                block_h=args.block_h,
                block_w=args.block_w,
                save_difference=args.save_difference,
                overwrite=args.overwrite,
            )
            print(f'Готово! {input_path.name} | прогонов: {len(rows)}')
        except Exception as exc:
            failed.append((str(input_path), str(exc)))
            print(f'Сбой! {input_path}: {exc}', file=sys.stderr)
    if failed:
        return 1
    print('\nВсе прогоны успешно завершены...')
    return 0

def _script_dir():
    return Path(__file__).resolve().parent

def _find_first_existing(base_dir, names):
    for name in names:
        candidate = base_dir / name
        if candidate.is_file():
            return candidate
    return None

def _looks_like_generated_output(path):
    parts_lower = [part.lower() for part in path.parts]
    stem_lower = path.stem.lower()
    generated_dir_markers = {
        'prepared_lab_dataset',
        'prepared_lab_dataset_auto',
        'batch_runs',
        'batch_runs_auto',
        '__pycache__',
    }
    if any(part in generated_dir_markers for part in parts_lower):
        return True
    generated_stem_markers = (
        '_restored',
        '_diff',
        '_size_and_quality',
        '_gray',
        '_bw_no_dither',
        '_bw_dither',
    )
    return stem_lower.endswith(generated_stem_markers)

def print_unified_help():
    print(
        "Использование:\n"
        "  python lab_2_work.py           #основной запуск по Lenna.png и car.png из папки со скриптом\n"
        "  python lab_2_work.py prepare-dataset --lena Lenna.png --color image.png [--out-dir ...]\n"
        "  python lab_2_work.py quality-sweep <inputs...> [--out-dir ...]\n"
    )

def auto_run_from_script_directory():
    #Обработка тестовых изображений из папки
    base_dir = _script_dir()
    lena_path = base_dir / 'Lenna.png'
    car_path = base_dir / 'car.png'
    missing = []
    if not lena_path.is_file():
        missing.append('Lenna.png')
    if not car_path.is_file():
        missing.append('car.png')
    if missing:
        print(
            'Запуск не выполнен: в папке со скриптом не найдены обязательные файлы: '
            + ', '.join(missing),
            file=sys.stderr,
        )
        print('Запуска положите рядом со скриптом Lenna.png и car.png.', file=sys.stderr)
        print('Либо же используйте одну из команд prepare-dataset или quality-sweep.', file=sys.stderr)
        return 2
    auto_inputs = [lena_path, car_path]
    print('Запуск программы...')
    print(f'Рабочая папка: {base_dir}')
    print('Для обработки выбраны файлы: Lenna.png, car.png')
    dataset_out_dir = base_dir / 'prepared_lab_dataset_auto'
    print(f'Подготовка набора данных: {dataset_out_dir}')
    dataset_status = prepare_lab_dataset_main([
        '--lena', str(lena_path),
        '--color', str(car_path),
        '--out-dir', str(dataset_out_dir),
    ])
    if dataset_status != 0:
        print('Подготовка набора данных завершилась с ошибкой...', file=sys.stderr)
        return dataset_status
    batch_out_dir = base_dir / 'batch_runs_auto'
    print(f'Запуск прогона по quality. Результаты будут сохранены в {batch_out_dir}')
    sweep_args = [str(path) for path in auto_inputs] + ['--out-dir', str(batch_out_dir)]
    return quality_sweep_main(sweep_args)

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return auto_run_from_script_directory()
    if args[0] in {'-h', '--help'}:
        print_unified_help()
        return 0
    command = args[0]
    rest = args[1:]
    if command == 'prepare-dataset':
        return prepare_lab_dataset_main(rest)
    if command in {'quality-sweep', 'sweep'}:
        return quality_sweep_main(rest)
    print(f'Неизвестная команда: {command}', file=sys.stderr)
    print_unified_help()
    return 2

if __name__ == '__main__':
    raise SystemExit(main())