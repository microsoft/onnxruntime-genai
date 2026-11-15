# Loading images from decoded pixels

> Until the matching onnxruntime-extensions change is merged, `cmake/deps.txt` builds Extensions from
> the contributor's fork. Switch it back to an upstream commit before merging.

`OgaLoadImagesFromPixels` loads images an application has already decoded, so it doesn't have to
encode them as PNG or JPEG for `OgaLoadImagesFromBuffers` to decode again. Both return `OgaImages`,
which the multimodal processor handles the same way.

```cpp
// An opaque or unpremultiplied BGRA bitmap, e.g. Skia's kBGRA_8888.
const void* data[] = {bitmap_pixels};
size_t size = bitmap_byte_size;  // at least (height - 1) * row_bytes + width * 4
uint32_t width = bitmap_width;
uint32_t height = bitmap_height;
size_t row_stride = bitmap_row_bytes;
auto images = OgaImages::LoadFromPixels(data, &size, &width, &height, &row_stride, 1, OgaPixelFormat_BGRA8);
auto inputs = processor->ProcessImages(prompt, images.get());
```

Each argument is an array with one entry per image, like `OgaLoadImagesFromBuffers`, and one
`OgaPixelFormat` applies to the whole batch. The pixels are copied, so the caller can free them
as soon as the call returns.

```python
images = og.Images.from_pixels(rgb)                        # uint8, shape (height, width, 3)
images = og.Images.from_pixels(bgra1, bgra2, format="BGRA8")
inputs = processor(prompt, images=images)
```

Python takes uint8 arrays of shape `(height, width, channels)`, top row first. Arrays with padded
rows are read in place; other layouts, such as transposed or flipped views, are copied to C order
first.

## Pixel layout

- `OgaPixelFormat_RGB8`, `OgaPixelFormat_RGBA8` and `OgaPixelFormat_BGRA8` give the byte order of
  each pixel in memory, not a packed integer in native byte order. Rows go top to bottom.
- `row_stride` is the distance between rows in bytes, at least `width * 3` for RGB8 and `width * 4`
  otherwise, so rows can be padded. The buffer must cover `(height - 1) * row_stride` plus one row of
  pixels; padding after the last row isn't needed.
- Images can be up to 16384 pixels per side and 100 million pixels, the same limits as the image
  decoders, and a batch up to 512 MiB of RGB. Invalid input fails before any pixels are copied (in Python,
  before any array is copied to C order).

## Alpha and color

Alpha is dropped without compositing, as the libpng decoder does for PNGs with transparency, so
pixels must be straight (unpremultiplied) or opaque. Convert premultiplied pixels before loading
them: with Skia, `readPixels` into a `kUnpremul_SkAlphaType` bitmap with no color space, which gives
the same values Skia's PNG encoders write. No color management, EXIF orientation or resizing
happens here.

## Processing

The processor configuration must start with `DecodeImage`. For pixel input it copies the pixels
instead of running a codec, keeping its `color_space` setting, and every later transform and the
model's prompt handling are unchanged. The outputs are identical to those for the same pixels saved
as a PNG and loaded with `OgaLoadImagesFromBuffers`, whenever Extensions decodes PNGs with libpng
(always on Linux, and on Windows and macOS with `OCOS_ENABLE_VENDOR_IMAGE_CODECS=OFF`).

Creating the processor still initializes its decoder, so a Windows process that can't use WIC (such
as a sandboxed browser process) still needs Extensions built with `OCOS_ENABLE_VENDOR_IMAGE_CODECS=OFF`.
