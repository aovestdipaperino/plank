# Third-party notices

## Microsoft Edit (`refs/edit`)

plank's built-in Ctrl-G editor (`src/miniedit/`) links the `edit` library from
the Microsoft Edit project and adapts its `bin/edit` draw code.

Microsoft Edit is licensed under the MIT License, Copyright (c) Microsoft
Corporation. The full license text is in `refs/edit/LICENSE`.

## iris (`refs/ds4/third_party/iris`)

The ds4 engine's image decoding (`ds4_image.c`, which plank links for the
DeepSeek V4 Flash vision path) uses the header-only PNG and JPEG decoders from
the iris project.

iris is licensed under the MIT License, Copyright (c) 2026 Salvatore
Sanfilippo. The full license text is in `refs/ds4/third_party/iris/LICENSE`.

## llama.cpp (Inkling oracle and reference)

`crates/inkling-engine/tools/oracle_dump.cpp` is derived from llama.cpp's
`examples/eval-callback/eval-callback.cpp`. The scalar and Metal layer-0 code
in `crates/inkling-engine/src/` (`reflayer0.rs`, `refops.rs`, `metal.rs`) are
reimplementations of `build_layer` in llama.cpp's `src/models/inkling2.cpp` at
commit 46f4da2. llama.cpp itself is not linked or shipped; only its output is
committed as test fixtures.

llama.cpp is licensed under the MIT License, Copyright (c) 2023-2026 The ggml
authors:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
