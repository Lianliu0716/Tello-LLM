# 工作紀錄

這份紀錄寫的是我在這個專案做過的事、測試結果和接下來要做的事。
原始專案來自 GaohaoZhou-ops/Tello-LLM，我的分支是 `lian_gemini_1216`。

---

## 目前的狀態（2026-12-27）

**流程：** 說話 → Whisper 在電腦上把聲音轉成文字 → 遠端伺服器上的模型（`qwen3.8:27b`）讀文字、看當下的相機畫面 → 決定怎麼飛 → 飛完再看一次畫面，直到完成指令

| 部分 | 現在用的 | 狀態 |
|---|---|---|
| 決定怎麼飛 | 遠端的 Ollama 伺服器 `qwen3.8:27b`，透過 Tailscale 連線 | ✅ 已連上並測試 |
| 看相機畫面 | 每個指令都附上當下畫面（縮成寬 640 的 JPEG） | ✅ 用照片和模擬器測過 |
| 自動分段飛到目標 | 飛完拍新照片問「完成了嗎？」，最多 6 次 | ✅ 模擬器測過，⏳ 還沒用真機測 |
| 聲音轉文字 | Whisper small（在自己電腦上跑），失敗時改用 Gemini | ✅ 已接進主程式，模擬器測過 |

---

## 時間軸

### 2026-12-11：環境設定和安全限制
- 建立 conda 環境 `drone`（Python 3.11）
- Windows 安裝 Ollama，WSL 設定成跟 Windows 共用網路（`.wslconfig` 裡設 `networkingMode=mirrored`）
- 防火牆開放 Tello 用的 UDP 連接埠（8889、8890、11111）
- 加入飛行安全限制：每次移動最多 100 公分；往前飛之前，先用前方距離感測器檢查有沒有障礙物
- 先在模擬器（`USE_REAL_DRONE = False`）測試，中文指令可以用

### 2026-12-13：地面檢查工具、保持連線
- `utils/ground_check.py`：只連線、讀狀態，不會起飛
- `utils/wifi_setup.py`、`utils/find_drone.py`：路由器模式，讓飛機連家裡的 Wi-Fi
- 飛機在空中等指令時，每 5 秒問一次電量，避免 Tello 超過 15 秒沒收到指令就自己降落
- 指令失敗時，會說明原因和該怎麼做

### 2026-12-16：換成 Gemini、語音控制、多段指令
- 模型改用 Gemini（`gemini-3.5-flash-lite`），API key 放在 `.env`
- 合併朋友 DatsunLee 的程式（`datsun` 分支）：語音控制、一句話執行多個指令
- 加入 pygame 影像視窗：按住空白鍵說話；`l` 降落；`x` 緊急停止；`q` 離開
- **真機測試多段指令**（紀錄在 `result/flight_2026-12-16_2153.log`、`.csv`）：
  - 「起飛，往前 60，降落」→ 三步都正確
  - 「起飛，右轉 90，後退 20，再右轉 90」→ 四步都正確
  - 「上 20、下 30、左 20、降落」→ 正確
  - 問題：有 2 次語音被聽錯；"look backward 20" 被理解成左轉 20 度；有一次聽對了 "Fly forward 50 cm"，但沒有動作
  - Gemini 回應時間：1.7～6.5 秒
- `utils/parse_flight_log.py`：把終端機的紀錄轉成 CSV 表格

### 2026-12-17：拍照功能（做影像 benchmark 用）
- 在視窗按 `c` 拍照，或說「拍照」，照片存到 `result/captures/`
- 拍了 43 張照片，打包成 `result/captures_lian_17122026.zip` 提供給研究使用
- 照片和紀錄都在 `result/`，這個資料夾不會被存進 git（2026-12-26 在 `.gitignore` 加了 `result/`）

### 2026-12-26：存檔
- commit `9dc3cb7`：拍照功能和飛行紀錄工具
- `config.py` 的 `USE_REAL_DRONE = True` 是飛真機時的臨時設定，刻意沒有存進去

### 2026-12-27：接上遠端的模型、看畫面、自動分段飛
**連上遠端伺服器**
- Windows 安裝 Tailscale，接受伺服器管理者的邀請，用 `curl http://<位址>/api/version` 測試，回應 `0.40.23`
- 伺服器位址放在 `.env` 的 `OLLAMA_HOST=`（不會上傳 git，也不要給別人）
- `config.py`：`LLM_PROVIDER = "ollama"`、`LLM_MODEL = "qwen3.8:27b"`。要換回 Gemini，把 `LLM_PROVIDER` 改成 `"gemini"`
- 模型會的事：文字、看圖片、選動作（tools）、思考（thinking）。**它聽不懂聲音**

**語音**
- 遠端的模型聽不懂聲音，所以改成：Gemini 只負責把聲音轉成文字，遠端的模型負責決定動作

**看畫面**
- 每個指令都附上當下的相機畫面（`SEND_CAMERA_FRAME = True`，`CAMERA_FRAME_WIDTH = 640`）
- 用拍好的照片測試：
  - 問「你看到什麼？」→ 能正確描述檯燈、瓶子、背包、窗戶（中文、英文都可以）
  - 說「fly to the lamp」→ 判斷「檯燈在前方約 2 公尺」，然後往前飛
  - 回應時間：大約 0.5～1.8 秒（休息過後的第一次大約 5 秒）

**自動分段飛**
- 問題：模型每次只看一張照片，所以「飛到檯燈」只會飛一段就停
- 第一個做法：給模型一個「再看一次」的按鈕，讓它自己按 → 不好用，它很少去按，而且普通指令也會漏掉步驟
- 最後的做法：飛完後，**程式**自動拍新照片問「完成了嗎？」，模型回 DONE 就停，沒完成就繼續飛下一段
  - 普通指令（例如「起飛往上 30」）會直接回 DONE，只多花大約 0.5 秒
  - 模擬器測試：畫面全黑時，模型轉了兩次去找，找不到就停下來說找不到，沒有亂飛
- 安全規則（都在 `config.py`）：
  - `AUTO_MAX_STEPS = 6`：一個指令最多自動檢查 6 次
  - `AUTO_STEP_MAX_CM = 50`：自動飛行時每段最多 50 公分
  - 有一步失敗就停
  - 在視窗按 `l`、`x`，或按空白鍵說話，都會打斷自動飛行
- 還不知道：真機導航準不準；找不到目標時，模型可能一次轉很大的角度（例如 180 度）

**本地聲音轉文字（測試中）**
- 原因：換場地之後網路可能比較差，聲音不上網會比較快、比較穩
- 在 drone 環境安裝 `faster-whisper`
- 模型下載到 WSL 的 `~/.cache/huggingface/hub/`，tiny、base、small 三個加起來約 680 MB
- 速度（4 秒錄音，只用 CPU）：

  | 方法 | 時間 |
  |---|---|
  | whisper-tiny | 0.26 秒 |
  | whisper-base | 0.38 秒 |
  | whisper-small | 1.02 秒 |
  | Gemini | 約 1.1 秒（網路慢的時候 2～6 秒） |

- 用自己的聲音測（`python utils/stt_benchmark.py`，7 句中英文，錄音存在 `result/stt/`）：
  - **第一次**：讓 Whisper 自己猜語言 → 常猜成韓文、俄文、波蘭文，然後一直重試，有時一句要卡 18～61 秒
  - **第二次**：只讓它在中文和英文之間選，而且不重試 → 時間穩定了

  | 方法 | 答對 | 每句時間 | 備註 |
  |---|---|---|---|
  | Gemini | 3/7 | 約 1.2 秒（要網路） | "go up 30" 聽成 "go opposite"；中文漏掉「起飛」，還變成簡體 |
  | whisper-base | 5/7 | 0.77 秒 | 英文很好，中文不行（「公分」聽成「公尺」） |
  | **whisper-small** | **6/7** | **2.0 秒** | 中英文都準，「公分」也聽對；有一句英文被誤判成中文 |
  | whisper-tiny | 3/7 | 0.55 秒 | 錯太多 |

- 結論：whisper-small 最準，而且不用網路、時間穩定，適合換場地時使用

**把 Whisper 接進主程式**
- 新檔案 `speech_to_text.py`：主程式和測試工具共用同一份 Whisper 程式
- `config.py`：`SPEECH_TO_TEXT = "whisper"`（或 `"gemini"`），`WHISPER_MODEL_SIZE = "small"`
- 程式啟動時在背景載入 Whisper，大約 1.4 秒
- Whisper 失敗時，如果 `.env` 有 GEMINI_API_KEY，會自動改用 Gemini
- 模擬器測試（用錄好的語音）：
  - "Take off and go up 30" → Whisper 2.25 秒 + 模型 0.86 秒 → 起飛、往上 30 ✅
  - 「起飛，往前飛五十公分」→ Whisper 2.11 秒 + 模型 0.81 秒 → 往前 50 ✅
  - 破音那句被聽成「我追星」→ 模型沒有亂飛，反問要做什麼 ✅
  - 從說完話到飛機開始動：大約 3 秒
- 現在飛行時只有「遠端伺服器」這一步需要網路

---

## 怎麼執行

```bash
conda activate drone
cd ~/project/drone
python main.py
```

- 模擬器：`config.py` 設 `USE_REAL_DRONE = False`（模擬器的畫面是全黑的）
- 真機：設 `USE_REAL_DRONE = True`，**電腦同時要有網路**，才能透過 Tailscale 連到遠端伺服器（語音轉文字不用網路）
  - 飛機的 Wi-Fi 沒有網路，所以要用路由器模式（飛機連家裡的 Wi-Fi），或用手機 USB 分享網路
- 視窗按鍵：按住空白鍵說話、`c` 拍照、`l` 降落、`x` 緊急停止、`q` 離開
- 真機電池大約只能飛 5 分鐘，每次測試要短

---

## 接下來要做的事
- [x] 用自己的聲音跑 `utils/stt_benchmark.py`，比較 Gemini 和 Whisper 的準確度
- [x] 把 whisper-small 接進主程式，取代 Gemini 轉文字（Gemini 留著當備用）
- [ ] 真機地面測試：不起飛，問「你看到什麼？」
- [ ] 真機短暫飛行：「起飛，然後飛到檯燈」，人站在旁邊，手放在 `l` 鍵上
- [x] 把 12/27 的修改存進 git，並上傳到 GitHub
