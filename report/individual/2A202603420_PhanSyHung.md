# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phan Sỹ Hùng
- MSSV: 2A202603420
- Link repo: https://github.com/KumaMichio/K5-L3A-Track3-Day18-PhanSyHung-2A202603420-MemorySystems4Agent — commit code đã chạy: `e56db4c` (log trong `lab/results/` sinh từ đúng code của commit đó).
- Môi trường: Windows 11 (10.0.26200), Python 3.14.3, venv chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Không dùng API key, không gọi mạng.
- Lệnh:

```bash
python -m venv .venv && source .venv/Scripts/activate   # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                          # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q      # 27 passed
python lab/tools/test_lab.py lab/tests/student -q         # 4 core + 6 bonus passed, 1 skipped (test B3 cần langchain_core; pass trong venv live)
python lab/src/benchmark.py                               # 2 bảng, chạy 2 lần cho output giống hệt
python lab/tools/test_lab.py -q                           # 57 passed, 1 skipped
```

## Thiết kế CP1–CP3

**Ba lớp nhớ tách riêng.**

| Lớp | Nơi lưu | Vòng đời | Dùng ở |
|---|---|---|---|
| Short-term (recent) | `CompactMemoryManager.state[thread]["messages"]` | Một thread, trên RAM | Baseline (toàn bộ lịch sử), Advanced (`keep_messages` message cuối) |
| Compact summary | `state[thread]["summary"]` (+ `summary_facts`, `summary_notes`) | Một thread, trên RAM | Advanced khi thread vượt `threshold_tokens` |
| Persistent profile | `state_dir/profiles/<user>/User.md` | Qua thread, qua instance | Chỉ Advanced |

**Estimator** (`estimate_tokens`): `0` nếu chuỗi rỗng/khoảng trắng, ngược lại `max(1, ceil(len(strip)/4))`. Xác định, dùng chung cho Baseline, Advanced, compact và benchmark.

**`UserProfileStore`**: mỗi user → `<root>/<user>/User.md`. `path_for` chỉ nhận id khớp `[\w][\w.-]*`, không chứa `..`, rồi kiểm tra `resolve()` vẫn nằm trong root → `../../outside`, `..\outside`, `C:/outside` đều bị `ValueError`. Vì Windows không phân biệt hoa thường, id có chữ hoa được thêm hậu tố hash (`Minh` ≠ `minh`). Đọc/ghi bằng `newline=""` để `file_size` đúng số byte UTF-8 trên mọi OS. `edit_text` thay đúng một lần, trả `False` nếu không tìm thấy. Helper `facts()` / `upsert_facts()` đọc–ghi các dòng `- field (Nhãn): giá trị`, giữ nguyên dòng không phải fact.

Ví dụ `User.md` sau Standard benchmark:

```markdown
# User.md

- name (Tên): DũngCT
- location (Nơi ở hiện tại): Huế
- profession (Nghề nghiệp hiện tại): MLOps engineer
- interests (Mối quan tâm kỹ thuật): Python, AI ứng dụng, RAG, evaluation, nghe lo-fi buổi tối, AI agent, benchmark memory, markdown
- favorite_drink (Đồ uống yêu thích): cà phê sữa đá
- response_style (Style trả lời mong muốn): ngắn gọn, rõ ý, có ví dụ thực tế, dạng bullet, có ví dụ thực chiến, nhấn trade-off, có cấu trúc
- favorite_food (Món ăn yêu thích): mì Quảng
- pet (Thú cưng): corgi tên Bơ
```

**Trích fact** (`extract_profile_updates`), heuristic tiếng Việt, theo `PROFILE_FIELDS`:

1. Tách câu (`vi_text.split_sentences`), **bỏ câu hỏi** (kết thúc `?` hoặc chứa ` gì`, `phải không`, `có biết`…) và yêu cầu nhắc lại.
2. Nơi ở / nghề: tách mỗi câu thành mệnh đề theo `, ; :`, `chứ`, `nhưng`, `dù`. Mệnh đề có dấu hiệu **phủ định/cũ** (`không còn`, `lúc đầu`, `trước đó`) hoặc **nhiễu** (`chỉ là nơi`, `đi họp`, `công tác`, `câu đùa`) bị bỏ. Trong mệnh đề còn lại, địa danh (`find_known_locations`) chỉ được nhận khi đứng ngay sau `ở / tại / sang` hoặc `nơi ở … là`; nghề (`<từ> engineer|developer|manager…`) khi đứng sau `làm / sang / nghề` hoặc `nghề … là`. Lấy giá trị khẳng định cuối cùng trong message.
3. Tên, đồ uống, món ăn, thú cưng: regex theo khuôn "mình tên là X", "đồ uống yêu thích là X", "món ăn yêu thích là X", "mình nuôi … X"; lọc giá trị giữ chỗ như `gì`.
4. Style: ánh xạ từ khóa sang trait chuẩn (`ngắn gọn`, `3 bullet`, `có ví dụ thực chiến`, `nhấn trade-off`…). Interests: các mục ngắn (≤ 4 từ) sau `thích / quan tâm đến / đang học` có thuật ngữ ASCII (Python, AI, RAG…).

**Correction**: field đơn (tên, nơi ở, nghề…) bị **ghi đè** bởi giá trị mới → `User.md` chỉ còn fact hiện hành, response không bao giờ liệt kê giá trị cũ. Field danh sách (`interests`, `response_style`) được **union** có giới hạn 12 mục.

**Compact** (`CompactMemoryManager.append`): sau khi append, nếu `tokens(summary) + Σ tokens(messages) > threshold_tokens` và còn message ngoài phần recent → chuyển phần cũ vào summary, giữ nguyên `keep_messages` message cuối, `compactions += 1` (chỉ khi thực sự có phần cũ bị nén; mỗi thread có counter riêng). Summary = `Facts:` (fact trích từ message cũ, **merge với fact của summary trước**, fact mới thắng) + `Notes:` (câu đầu ≤ 80 ký tự của tối đa 6 message user gần nhất). Nhờ vậy summary có kích thước gần như cố định và không mất fact sau nhiều lần nén.

**Agent**:
- `BaselineAgent`: lịch sử theo `thread_id`; prompt mỗi lượt = toàn bộ lịch sử thread (gồm message hiện tại một lần); trả lời bằng cách đọc lại lịch sử của *chính thread đó*. Không tạo file, thread mới = quên.
- `AdvancedAgent._reply_offline`: trích fact → `upsert_facts` vào `User.md` → append user vào compact → prompt = `User.md` + summary + recent → response từ `User.md` **đọc lại từ đĩa** (`profile_store.facts`) → append assistant → cộng counter. Cả hai agent dùng chung `answer_from_facts`: câu hỏi → liệt kê đúng field được hỏi với giá trị hiện tại; câu khẳng định → xác nhận ngắn.

## Hai bảng benchmark CP4

Log đầy đủ: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Cấu hình mặc định: `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard** — 10 conversation, 101 lượt, 14 câu recall

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------:|------:|------:|-----:|----:|---:|
| Baseline | 2683 | 11934 | 0 | 1 | 0 | 0 |
| Advanced | 2732 | 24804 | 1 | 5 | 612 | 0 |

**Long-context stress** — 1 conversation, 16 lượt, 3 câu recall

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------:|------:|------:|-----:|----:|---:|
| Baseline | 2714 | 22292 | 0 | 1 | 0 | 0 |
| Advanced | 2730 | 8628 | 1 | 5 | 361 | 11 |

**Công thức quality (0–5)** — `heuristic_quality(answer, expected)`:
- `3 × coverage`, với coverage = số chuỗi kỳ vọng xuất hiện / tổng;
- `+1` nếu câu trả lời ≤ 60 token ước lượng, `+0.5` nếu ≤ 120;
- `+1` nếu coverage > 0 và câu trả lời không thừa nhận thiếu thông tin ("chưa có thông tin"…);
- câu rỗng = 0; kẹp vào [0, 5]. Baseline đạt 1 chỉ nhờ điểm ngắn gọn. Đây là heuristic so khớp chuỗi, **không** phải đánh giá ngữ nghĩa của LLM.

**Recall**: chuẩn hóa NFC + `casefold()` cả hai phía; đủ tất cả = 1, một phần = 0.5, không có hoặc expected rỗng = 0; lấy trung bình theo câu.

**Phạm vi đếm**:
- *Agent tokens only* = Σ `estimate(user) + estimate(response)` của mọi lượt, cả training lẫn recall, không cộng lịch sử lặp lại.
- *Prompt tokens processed* = Σ theo lượt của context thực sự dùng: Baseline = toàn bộ lịch sử thread; Advanced = `User.md` + summary + recent (message hiện tại nằm trong recent, đếm đúng một lần). Không có system prompt.
- *Compactions* và hai cột token cộng trên **mọi** thread của suite (training + từng thread recall). *Memory growth* = Σ kích thước `User.md` sau − trước của mọi user trong suite.

**Giao thức & state sạch**: mỗi (suite, agent) chạy trong `tempfile.TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=tmp)`, agent mới, `force_offline=True`. Conversation chạy đúng thứ tự file; training thread `"<agent>:<user>:<idx>-<id>:train"`; **mỗi câu recall một thread mới** `…:recall-<k>` hỏi ngay sau conversation đó. Hồ sơ được giữ qua các conversation cùng suite. `expected_contains` chỉ đi vào `recall_points`/`heuristic_quality`. Chạy benchmark hai lần → `diff` hai output **giống hệt** (đã kiểm tra khi lưu log).

## Phân tích và test CP5

**Recall qua instance mới.** Baseline = 0 ở cả hai suite: mỗi câu recall nằm trong thread mới nên nó không có lịch sử nào (đúng thiết kế đối chứng — trong cùng thread nó vẫn nhớ, xem test `cp2`). Advanced = 1 vì `User.md` nằm trên đĩa và được đọc lại mỗi lượt; test `test_advanced_recalls_after_instance_restart` và test cá nhân `test_cross_session_recall` tạo instance mới (RAM trống) rồi vẫn trả lời đúng.

**Tại sao Advanced tốn hơn ở hội thoại ngắn (Standard: 24804 vs 11934 prompt token, ~2.1×).** Mỗi conversation Standard chỉ ~10 lượt ngắn, tổng lịch sử < 600 token nên không bao giờ compact (0 compactions). Advanced vẫn phải mang `User.md` (~150 token khi đầy) vào *mọi* lượt, kể cả 14 lượt recall, trong khi lịch sử thread ngắn của Baseline nhỏ hơn thế ở phần lớn lượt. Persistent memory là chi phí cố định mỗi lượt; nó chỉ lời khi lịch sử dài.

**Compact ở thread dài (Stress: 8628 vs 22292, giảm ~61%).** 16 lượt rất dài (~150–200 token/lượt): prompt Baseline tăng bậc hai vì lượt thứ k phải xử lý lại k lượt trước. Advanced compact 11 lần; mỗi lượt chỉ mang `User.md` + summary (~cố định) + 4 message gần nhất → tăng tuyến tính. Recall vẫn 1 vì fact đã vào `User.md` và vào `Facts:` của summary.

**Token hội thoại vs token prompt.** "Agent tokens only" gần như bằng nhau giữa hai agent (2683 vs 2732; 2714 vs 2730) vì cả hai nhận cùng input và trả lời ngắn — chênh lệch nằm ở response recall của Advanced dài hơn (liệt kê fact). Khác biệt chi phí thật nằm ở cột prompt: đó là lượng ngữ cảnh model phải đọc lại, gần hơn với hóa đơn input token nếu chạy LLM thật.

**Memory growth.** 612 byte (Standard) / 361 byte (Stress): file tăng khi có fact mới, nhưng correction *thay* dòng chứ không append, nên file không phình theo số lượt. Rủi ro còn lại: field danh sách (`interests`, `response_style`) chỉ union — giới hạn 12 mục nhưng có thể chứa mục lỗi thời (ví dụ "dạng bullet" và "3 bullet" cùng tồn tại nếu user không ghi số).

**Fact sai & summary mất thông tin.**
- Extraction là heuristic: chỉ nhận địa danh trong `KNOWN_LOCATIONS`, nghề có đuôi tiếng Anh (`engineer`, `developer`…). "Mình là bác sĩ" hay "mình ở Pleiku" sẽ bị bỏ sót. Cách diễn đạt phủ định lạ ("hết ở Huế rồi") có thể không được nhận là correction → fact cũ còn lại.
- Interest lọc theo thuật ngữ ASCII nên lọt mục như "nghe lo-fi buổi tối" — không sai nhưng không phải "kỹ thuật".
- Summary `Notes:` chỉ giữ câu đầu ≤ 80 ký tự của 6 message user gần nhất; chi tiết như số liệu WMO/X-59 trong stress test **bị mất** sau compact. Fact ổn định không mất nhờ `Facts:` + `User.md`, nhưng nội dung hội thoại dài thì có. Đây là lý do test prompt-load không tự chứng minh summary đủ.
- So khớp chuỗi: một response liệt kê cả "Đà Nẵng, Huế" vẫn được recall = 1 dù sai nghĩa. Thiết kế `answer_from_facts` chỉ in giá trị hiện tại để tránh điều này, và test correction kiểm tra cả giá trị **không** được xuất hiện.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`; log [`pytest-student.txt`](../../lab/results/pytest-student.txt) gồm 4 test này + 6 test bonus: 10 passed, 1 skipped). Mọi test dùng `tmp_path` qua `make_config` (state riêng, `threshold=120`, `keep=2`) và dữ liệu **ngoài dataset** (tên, thành phố, nghề khác):
1. `test_user_markdown_read_write_edit` — CRUD, edit chỉ lần đầu, edit miss = False, đọc lại từ instance mới, `minh`/`Minh` không dùng chung file, 5 id độc bị `ValueError`; agent học "Hải Phòng / data analyst" → đính chính "Cần Thơ / ML engineer" + nhiễu "Singapore chỉ là nơi đi công tác" + câu hỏi → file chỉ còn giá trị mới.
2. `test_compact_trigger` — ≥ 2 lần nén, recent đúng nội dung + thứ tự, fact ở message đầu ("Bảo Châu", "mèo tên Mướp") còn trong summary, summary ngắn hơn phần bị thay, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall` — Baseline nhớ cùng thread / quên thread mới; Advanced instance mới trả lời đủ tên + nơi ở + nghề; user thứ hai không lẫn.
4. `test_compact_reduces_prompt_load_on_long_thread` — 31 lượt dài: Advanced compact, prompt < 1/3 Baseline, token hội thoại xấp xỉ nhau, và vẫn nhớ tên + đồ uống nêu ở lượt đầu.

Log autograder: [`pytest-core.txt`](../../lab/results/pytest-core.txt) (27 passed); toàn bộ suite 57 passed, 1 skipped.

**Một lỗi đã tìm và sửa.** Lần chạy benchmark đầu, Advanced Standard recall = **0.929** (13.5/14). Debug theo từng câu cho thấy câu "Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình." nhận response "Đã ghi nhận." — nó không kết thúc bằng `?` và không chứa "giúp", nên bị coi là câu khẳng định. Không thể coi mọi câu bắt đầu bằng "Nhắc lại" là câu hỏi, vì turn cuối stress ("Nhắc lại lần cuối cho chắc: tên DũngCT Stress, …") là lời khẳng định chứa fact. Cách sửa (`is_recall_request`): câu bắt đầu bằng `nhắc lại / nhớ lại / kể lại` là yêu cầu **chỉ khi** không trích được fact nào từ câu đó. Kiểm lại: recall Standard = 1.0, Stress vẫn 1.0, 27 autograder vẫn pass. Lỗi phụ: interest rác "tin này" (từ "Mình thích tin này vì…") do "tin" là chữ ASCII → thêm danh sách từ tiếng Việt không dấu bị loại.

## Bonus và tự đánh giá

Bonus được thêm **sau** bản nộp core (`e56db4c`) và không làm đổi kết quả core: `benchmark.txt` chạy lại trên code có bonus vẫn giống từng byte, autograder vẫn 27/27. Test bonus nằm riêng ở [`lab/tests/student/test_bonus.py`](../../lab/tests/student/test_bonus.py) (6 test, 7 trường hợp).

Tái hiện:

```bash
python lab/src/benchmark.py --bonus        # B1 + B2 offline → lab/results/bonus-offline.txt
# B3, trong venv riêng đã cài lab/config/requirements-live.txt, với Ollama local:
ollama pull qwen2.5:1.5b
LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:1.5b LAB_FORCE_OFFLINE=0 python lab/src/benchmark.py --live
                                           # → lab/results/bonus-live-benchmark.txt
```

### B1 — Confidence threshold có tác dụng

`extract_profile_candidates` trả mọi fact ứng viên kèm confidence: khuôn tường minh ("mình sống ở X") = 0.9, có dấu hiệu đính chính ("đính chính", "giờ", "chuyển sang") = 0.95, suy luận lỏng (interest, "mình vẫn uống X") = 0.75, style = 0.8, hoạt động tạm thời cho nơi ở/nghề ("hôm nay", "tối nay") = 0.5, câu dè dặt/dự định ("có lẽ", "đang cân nhắc", "sắp", "dự định") = 0.35. `AdvancedAgent` chỉ ghi fact có confidence ≥ `config.confidence_threshold` (mặc định 0.7) và trả các fact bị bỏ trong `skipped_low_confidence` để kiểm tra. `extract_profile_updates` giữ đúng hợp đồng `dict[str, str]`.

Đối chứng với hội thoại ngoài dataset (sống ở Hải Phòng, làm data engineer → "Có lẽ năm sau chuyển sang Đà Lạt" → đính chính "thực ra đã chuyển sang Cần Thơ" → "Hôm nay làm việc ở Hà Nội" → "đang cân nhắc làm product manager"); điểm = recall nhưng bằng 0 nếu câu trả lời có giá trị sai/cũ:

| Ngưỡng | Điểm probe | Câu trả lời | Recall Standard | Recall Stress |
|---:|---:|---|---:|---:|
| 0.0 | 0.333 | Hà Nội / product manager (sai) | 1.000 | 1.000 |
| **0.7** | **1.000** | Cần Thơ / data engineer | 1.000 | 1.000 |
| 0.95 | 0.333 | Cần Thơ, nhưng tên và nghề = "chưa có thông tin" | 0.357 | 0.333 |

Không lọc thì hoạt động tạm thời và dự định ghi đè fact thật. Ngưỡng quá cao lại bỏ cả fact tường minh, làm recall dataset rơi xuống ~0.35. Ngưỡng 0.7 là điểm cân bằng. Rủi ro: confidence là heuristic theo từ khóa, nên câu "có lẽ" dùng như từ đệm cho một fact thật sẽ bị bỏ.

### B2 — Memory decay có kiểm soát

Khi bật (`MEMORY_DECAY_HALF_LIFE_DAYS`, hoặc gán `agent.decay_policy`), mỗi dòng fact trong `User.md` mang `<!-- seen=<epoch> n=<số lần xác nhận> -->`. Nhắc lại cùng giá trị thì `n += 1`; giá trị mới (correction) thì `n = 1`. `strength = n × 0.5^(tuổi_ngày / half_life)`; fact có strength < `min_strength` bị loại khỏi câu trả lời và bị xóa khỏi file (`prune_stale`). `name` được miễn phân rã. Mặc định decay **tắt**, nên core không đổi. Thời gian lấy qua `agent.clock` nên test hoàn toàn xác định.

Đối chứng (half-life 30 ngày, ngưỡng 0.25; mèo được nhắc 3 lần ở ngày 0/5/10, các fact khác nhắc 1 lần ở ngày 0):

| Chế độ | Ngày 10 | Ngày 45 | Ngày 75 | Ngày 130 |
|---|---|---|---|---|
| Decay off | tên, nơi ở, món ăn, thú cưng (166 B) | như cũ (166 B) | như cũ (166 B) | như cũ (166 B) |
| Decay on | tên, nơi ở, món ăn, thú cưng (282 B) | như cũ (282 B) | tên, thú cưng (126 B) | tên (63 B) |

Tác động: memory bị chặn tăng trưởng, và fact được xác nhận nhiều lần sống lâu hơn. Nguy cơ: **quên fact vẫn đúng**. Người dùng vẫn sống ở Đà Lạt ở ngày 75, nhưng agent đã quên vì không ai nhắc lại. Test `test_b2_decay_forgets_unconfirmed_facts_on_schedule` kiểm cả việc nhắc lại thì fact hồi phục. Metadata cũng làm file lớn hơn khi chưa phân rã (282 so với 166 B). Thực tế nên chỉ áp decay cho field dễ thay đổi (nơi ở, sở thích), không áp cho tên hay dị ứng, hoặc hỏi xác nhận thay vì xóa thẳng.

### B3 — Live mode

`_maybe_build_langchain_agent` ở cả hai agent dùng `build_chat_model(config.model)` (không sửa `model_provider.py`), giới hạn output 200 token, và chỉ bật khi `config.live_mode` và `force_offline=False`. Test và benchmark offline luôn ép offline. Baseline live gửi system prompt + toàn bộ lịch sử thread. Advanced live gửi system prompt có `User.md` + summary + recent messages. Việc **ghi** memory vẫn dùng extractor + confidence + decay offline, nên xác định và kiểm toán được. Token provider báo về được cộng riêng (`live_input_tokens`). Test `test_b3_live_path_injects_profile_and_counts_tokens` dùng model giả, không gọi mạng.

Chạy thật với Ollama local, `qwen2.5:1.5b`, temperature 0, GPU GTX 1050 Ti 4 GB (log [`bonus-live-benchmark.txt`](../../lab/results/bonus-live-benchmark.txt); không có API key hay secret nào, vì Ollama chạy local):

| Suite | Agent | Recall offline → live | Quality live | Prompt (ước lượng) | Input token provider báo | Thời gian |
|---|---|---|---:|---:|---:|---:|
| Stress | Baseline | 0 → 0.167 | 1.83 | 40196 | 41346 | 107 s |
| Stress | Advanced | 1 → **1** | 5 | 12976 | 16587 | 87 s |
| Standard | Baseline | 0 → 0.179 | 1.8 | 20281 | 33042 | 70 s |
| Standard | Advanced | 1 → **1** | 5 | 37630 | 58394 | 116 s |

Nhận xét:
- Baseline live "đạt" 0.17–0.18 recall chỉ nhờ **bịa** ("Nguyễn Văn A", "nước cam", "Hà Nội", "nuôi con gái") hoặc chép lại từ câu hỏi. Điều này cho thấy recall so khớp chuỗi không phân biệt được trả lời đúng với trùng hợp.
- Advanced giữ recall 1 với model thật vì fact nằm sẵn trong prompt. Có một câu trả lời đúng tại thời điểm hỏi nhưng dễ nhầm: ở conv-05 model nói "backend engineer", vì correction sang MLOps chỉ xuất hiện ở conv-06.
- Response thật dài hơn response offline, nên compact kích hoạt nhiều hơn (Stress: 28 lần so với 11 offline; Standard: 4 so với 0). Trade-off ngắn/dài vẫn giữ: Advanced tốn hơn ~1.8× ở Standard nhưng chỉ bằng ~1/3 Baseline ở Stress. Input token provider báo cao hơn ước lượng (chat template, system prompt, tokenizer tiếng Việt), nhưng chênh lệch giữa hai agent cùng chiều.
- Chi phí và rủi ro: chạy local không tốn tiền nhưng chậm (~1 s/lượt) và model 1.5B trả lời kém. Với API trả phí, chi phí tỉ lệ với cột input token (khoảng 58k token cho Standard Advanced). Gửi hồ sơ người dùng lên provider ngoài là rủi ro riêng tư, nên demo chỉ dùng dữ liệu giả. Kết quả live không xác định tuyệt đối giữa các phiên bản model/runtime, nên không thay cho phép đo offline.

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator | 5/5 |
| C2 | CRUD + path | 10/10 |
| C3 | Compact | 14/15 — summary mất chi tiết nội dung dài (chỉ giữ fact + note ngắn) |
| C4 | Baseline | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction / nhiễu / tách user | 9/10 — heuristic phụ thuộc từ khóa và danh sách địa danh |
| C7 | Định nghĩa chỉ số | 10/10 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo + bằng chứng | 10/10 |
| | **Bắt buộc** | **98/100** |
| B1 | Confidence threshold | 3/3 |
| B2 | Memory decay | 3/3 |
| B3 | Live mode (Ollama local) | 3/4. Đã chạy và đối chứng thật, nhưng chỉ với một model nhỏ local, chưa thử provider có API key |
| | **Bonus** | **9/10** |

## AI, tài liệu tham khảo và khó khăn

- **AI**: dùng Claude Code (Anthropic) để đọc đề, lập kế hoạch theo CP1→CP5, gợi ý cấu trúc code/regex và soạn khung báo cáo. Tôi kiểm chứng bằng cách chạy autograder, test cá nhân, benchmark hai lần, in từng câu recall không đạt để debug, và đọc `User.md` sinh ra để đối chiếu với response. Mọi số liệu trong báo cáo lấy từ log trong `lab/results/`.
- **Tài liệu**: `docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`; helper `lab/src/vi_text.py`.
- **Khó khăn / quyết định**:
  - Phân biệt correction và nhiễu bằng tách mệnh đề + từ khóa phủ định thay vì regex cho từng câu dataset — để chạy được trên câu khác (đã thử Hải Phòng→Cần Thơ, Singapore công tác).
  - Chọn ghi đè field đơn thay vì lưu lịch sử fact: đơn giản và không bao giờ trả lời kèm giá trị cũ, đổi lại mất dấu vết "trước đây ở đâu".
  - Chấp nhận Advanced đắt hơn ở hội thoại ngắn; có thể giảm bằng cách chỉ nạp các field liên quan của `User.md` vào prompt — chưa làm.
