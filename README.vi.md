<div align="center">

<img src="https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi/resolve/main/assets/cover.webp" alt="Eliana-ASR" width="720">

# Eliana-ASR

**Nhận dạng giọng nói tiếng Việt: chép lời file và nhận dạng trực tiếp bằng cùng một bộ trọng số, chạy trên CPU**

[English](https://github.com/nhathoang0110/eliana-asr/blob/main/README.md) · **Tiếng Việt**

[![PyPI](https://img.shields.io/pypi/v/eliana-asr)](https://pypi.org/project/eliana-asr/)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-Eliana--ASR--2.0--vi-yellow)](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20d%C3%B9ng%20th%E1%BB%AD-Space-blue)](https://huggingface.co/spaces/nhathoangdev/eliana-asr)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Tests](https://github.com/nhathoang0110/eliana-asr/actions/workflows/publish.yml/badge.svg)](https://github.com/nhathoang0110/eliana-asr/actions/workflows/publish.yml)

</div>

Gói Python cho [Eliana-ASR-2.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi) (363 triệu tham số) và bản trước [Eliana-ASR-1.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-1.0-vi). Cùng một bộ trọng số vừa nhận dạng toàn bộ file (offline), vừa nhận dạng trực tiếp từ micro (streaming, mỗi đoạn 0,48 giây). Gói chạy trên CPU laptop, không cần GPU, và audio không rời khỏi máy.

Trong các model mở nhận dạng tiếng Việt chạy được streaming, tối đa 400 triệu tham số, Eliana-ASR-2.0-vi có **lỗi thấp nhất trên cả nhóm A lẫn nhóm B**, ở cả hai chế độ:

| WER % (càng thấp càng tốt) | Tham số | Nhóm A, streaming | Nhóm A, offline | Nhóm B, streaming | Nhóm B, offline |
|---|---:|---:|---:|---:|---:|
| **Eliana-ASR-2.0-vi** (đoạn 0,48 s) | 363M | **4,98** | **4,19** | **15,84** | **14,40** |
| VietNote-Zipformer-78M-Streaming (đoạn 0,64 s) | 72M | 6,81 | 5,51 | 17,29 | 15,77 |
| Zipformer-30M-RNNT-Streaming (đoạn 0,64 s) | 25M | 5,97 | 6,59 | 18,89 | 18,93 |
| VieGem-ASR (đoạn 0,48 s) | 359M | 7,77 | 6,36 | 20,92 | 19,15 |
| Eliana-ASR-1.0-vi (đoạn 0,48 s) | 353M | 5,43 | 4,70 | 17,68 | 16,44 |

Nhóm A gồm 8 tập test công khai; nhóm B gồm VietMed, bốn tập test công nghệ, tài chính, giáo dục, hành chính, và Speech-MASSIVE. Bảng so sánh đầy đủ 31 hệ thống và cách đo nằm trên [model card](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi). Mọi con số đều tái lập được bằng [vi-asr-bench](https://github.com/nhathoang0110/vi-asr-bench).

## Mục lục

- [Cài đặt](#cài-đặt)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Tùy chọn](#tùy-chọn)
- [Tốc độ trên CPU](#tốc-độ-trên-cpu)
- [Streaming và audio dài](#streaming-và-audio-dài)
- [Ngắt câu theo khoảng lặng (endpointing)](#ngắt-câu-theo-khoảng-lặng-endpointing)
- [Tải model](#tải-model)
- [Phiên bản](#phiên-bản)
- [Giấy phép](#giấy-phép)

## Cài đặt

```bash
pip install -U eliana-asr
```

Cần `-U` nếu máy đã cài bản cũ: không có nó, pip giữ nguyên gói cũ, mà Eliana-ASR-2.0-vi cần gói từ bản 2.0.0 trở lên.

Cần Python 3.10 trở lên. WAV, FLAC, OGG và MP3 được đọc bằng libsndfile; các định dạng khác (M4A, WebM...) cần cài `ffmpeg` trên máy.

## Bắt đầu nhanh

Chép lời một file:

```python
from eliana_asr import ElianaASR

model = ElianaASR.from_pretrained("nhathoangdev/Eliana-ASR-2.0-vi")   # hoặc đường dẫn tới thư mục trên máy
text = model.transcribe("phong_van.wav")                               # các định dạng phổ biến, tự chuyển về mono 16 kHz
print(text)
```

Nhận dạng trực tiếp bằng chính model đó:

```python
stream = model.stream()
for chunk in microphone(sample_rate=16000):   # nguồn audio của bạn: từng khối float32 (hoặc int16) mono, dài bao nhiêu cũng được
    partial = stream.feed(chunk)              # kết quả tạm thời tính đến hiện tại
print(stream.finish())                        # kết quả cuối cùng
```

`microphone(...)` là nguồn audio bất kỳ trả về các khối mẫu mono 16 kHz. Đầu ra toàn chữ thường, **không có dấu câu và chữ hoa**.

## Tùy chọn

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `from_pretrained(..., device=)` | `"cpu"` | `"cuda"`, `"cuda:1"`, `"mps"`... |
| `from_pretrained(..., dtype=)` | `None` | CPU: fp32. CUDA: autocast bf16 (head CTC vẫn tính bằng fp32). Chỉ định bằng `"float32"` hoặc `"bfloat16"`. |
| `num_threads=` ở `from_pretrained` hoặc `stream` | `None` | Số luồng CPU; `None` dùng tối đa 2 luồng khi streaming và tối đa 8 luồng khi chép lời file, `0` giữ nguyên cài đặt của torch. |
| `transcribe(audio, sample_rate=)` | 16000 | `audio` là đường dẫn file, mảng hoặc tensor mẫu âm thanh, hoặc danh sách các đầu vào đó (khi đó trả về danh sách). |
| `stream(stable_partials=)` | `False` | Xem [Streaming và audio dài](#streaming-và-audio-dài). |
| `stream(endpoint=)` | `False` | Xem [Ngắt câu](#ngắt-câu-theo-khoảng-lặng-endpointing). |

Sau mỗi lần gọi, gói trả lại cài đặt luồng cũ của torch. Dùng nhiều luồng hơn làm streaming chậm đi rõ rệt, nhất là trên CPU có cả nhân hiệu năng lẫn nhân tiết kiệm điện.

## Tốc độ trên CPU

Eliana-ASR-2.0-vi, đo với cài đặt mặc định:

| | Apple M4 | Intel Core i9-14900K |
|---|---:|---:|
| Streaming 25 giây audio | 8,5 s | 6,6 s |
| Đoạn 0,48 giây chậm nhất | 0,20 s | 0,13 s |
| Chép lời file 60 giây | 2,0 s | 1,9 s |

Eliana-ASR-1.0-vi chạy nhanh như vậy. Từ bản 2.0.0, gói tính khối convolution của bản 2.0 nhanh hơn nhiều lần trên CPU không có oneDNN, như chip Apple.

## Streaming và audio dài

Model xử lý audio theo từng đoạn 0,48 giây: chữ của một đoạn hiện ra ngay khi nhận đủ audio của đoạn đó (cộng thời gian tính), và mỗi lần gọi `feed` chỉ tính phần audio mới nhờ KV-cache.

Model được train trên các câu dài tối đa 30 giây, nên audio dài được chia thành các phân đoạn tối đa 28 giây, đúng như cách `transcribe` chia file: cắt tại cửa sổ 0,2 giây yên lặng nhất trong khoảng giây thứ 20–28 của phân đoạn. Điểm cắt chỉ xác định được khi phân đoạn vượt quá 28 giây. Có hai chế độ:

- **`model.stream()` (mặc định): không phải chờ.** Sau giây thứ 20,1 của một phân đoạn, kết quả tạm thời lấy từ một bản sao của bộ giải mã tiếp tục xử lý phân đoạn đó. Khi phân đoạn vượt quá 28 giây, điểm cắt được chọn: phần văn bản trước điểm cắt được chốt, phân đoạn mới bắt đầu từ điểm cắt và xử lý bù phần audio từ đó tới hiện tại (tối đa 7,9 giây, ngay trong lần gọi `feed` đó). Vài giây cuối của kết quả tạm thời có thể thay đổi vào lúc này.
- **`model.stream(stable_partials=True)`:** văn bản tạm thời chỉ nối dài thêm và không bao giờ bị sửa lại, nhưng sau giây thứ 20,1 của một phân đoạn sẽ tạm dừng cập nhật cho tới khi xác định được điểm cắt (trễ so với audio tối đa khoảng 8 giây).

Hai chế độ cho cùng kết quả cuối, trùng với `model.decode_waveforms(..., chunk_frames=12)` trên toàn bộ audio. Với audio không quá 28 giây thì không có điểm cắt: kết quả tạm thời không bao giờ bị sửa lại, và `finish()` chỉ bổ sung chữ của đoạn cuối chưa đủ 0,48 giây.

## Ngắt câu theo khoảng lặng (endpointing)

Với micro trực tiếp, `model.stream(endpoint=True)` tự ngắt câu khi người nói ngừng, theo cách của sherpa-onnx và WeNet: khoảng lặng là số khung blank liên tiếp ở cuối đầu ra của model, xét ở cuối mỗi đoạn 0,48 giây.

```python
stream = model.stream(endpoint=True)
for chunk in microphone(sample_rate=16000):
    stream.feed(chunk)
    if stream.is_endpoint:               # vừa xong một câu
        print(stream.committed[-1])
    else:
        print(stream.partial, end="\r")  # câu đang nói
```

- **Ngừng 1,2 giây sau khi đã có chữ:** câu được chốt vào `stream.committed` (không bao giờ đổi nữa), `is_endpoint` bật lên, câu tiếp theo bắt đầu từ trạng thái mới (kèm 0,24 giây cuối của khoảng lặng). Vì xét theo đoạn 0,48 giây, câu được chốt khoảng 1,2–1,7 giây sau từ cuối cùng.
- **Khoảng lặng còn phải thật sự nhỏ:** 0,48 giây cuối của nó nhỏ hơn mức giọng nói gần đây ít nhất 8 dB. Có lúc model không ra chữ hơn một giây trong khi người nói vẫn đang nói; bước kiểm này giữ cho câu không bị cắt ở đó.
- **Im lặng 2,4 giây mà chưa có chữ nào:** bỏ đoạn im lặng đó, không tạo câu rỗng.
- **Nói liền quá 28 giây không nghỉ:** cắt như mô tả ở trên.

Các ngưỡng chỉnh được bằng `EndpointConfig` (đặt `None` để tắt một luật). `stream.reset()` bỏ hết audio và chữ mà không xử lý phần còn lại; `finish()` cũng xóa `committed`, nên hãy giữ lại kết quả nó trả về.

Mặc định `endpoint=False`: không ngắt câu, hoạt động như mục trước. Khi bật, mỗi câu được giải mã riêng nên kết quả không còn trùng `decode_waveforms`, nhưng vẫn giống nhau dù `feed` nhận audio theo khối lớn hay nhỏ.

## Tải model

`from_pretrained` tải `config.json`, `model.safetensors` và `units.model`. Nếu `model.safetensors` không kèm sẵn encoder (`"bundled": false` trong `config.json`), gói tự tải thêm `model.safetensors` của [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) theo đúng revision đã cố định và lấy phần encoder âm thanh (audio tower) từ đó.

## Phiên bản

| Gói | Model đọc được | Ghi chú |
|---|---|---|
| 2.0.0 | Eliana-ASR-1.0-vi, Eliana-ASR-2.0-vi | Khối convolution trong lớp đọc; mức phạt blank đọc từ `config.json` |
| 1.0.0 | Eliana-ASR-1.0-vi | Bản đầu tiên |

## Giấy phép

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): chỉ dùng phi thương mại. Encoder âm thanh lấy từ [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2), theo giấy phép [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license) (giấy phép Gemma 4).
