# VRFT PID/PD 控制器調教與管路延遲模擬平台

針對**一階響應含管路延遲（FOPDT）**系統設計的 **VRFT（Virtual Reference Feedback Tuning）** 調教、參數限制最佳化、視覺化模擬與線上資料串接框架。

---

## 專案結構

| 檔案 | 功能說明 |
| --- | --- |
| `plant_env.py` | 隨機未知一階延遲反應模型（`UnknownFirstOrderPlant`）、Gym 開迴路環境（`ProcessGymEnv`）與閉迴路訓練資料產生器（含前後穩態靜止區段，供充分激勵偵測示範）。 |
| `vrft_tuner.py` | 閉迴路 **IV-VRFT** 最佳化核心：內建**充分激勵區段自動偵測（PE）**、**3D Box-Constrained Active-Set QP**（硬限制 `Kp / Ki / Kd / Output High Limit`）、**積分項（I）開關（微分項 D 常開）**，並提供可直接 `import` 的 `vrft_tune(y, u, bounds, ...)` 函式。 |
| `pid_controller.py` | 離散 PID/PD 控制器：支援濾波微分項、Output High/Low Limit 輸出限制、條件積分抗飽和（anti-windup）、無擾動切換（bumpless transfer），以及當 `Ki = 0` 時自動切換為純 PD 控制。 |
| `data_interface.py` | 可插拔資料介面（`PlantDataInterface`）：預設使用隨機模擬模型（`SimulatedPlantInterface`），可切換為線上即時 5 秒讀寫＋前 8 小時歷史閉迴路資料介面（`OnlinePlantInterface`、`OnlineControlLoop`）。 |
| `server.py` | HTTP 後端伺服器，連接資料介面與前端儀表板，支援 CLI `--provider` 參數切換模擬或線上資料來源。 |
| `index.html` | 零外部 CDN 依賴的 HTML5 Canvas 互動式視覺化平台（Live Gym、Before vs After 對比、Training Data + PE 選取區段標示）。 |
| `requirements.txt` | Python 套件依賴清單（`numpy>=1.26.0`）。 |
| `test_vrft_pipeline.py` | 自動化驗證測試（管路延遲、10 組隨機種子 PD/PID、Box Constraints、8 小時歷史 PE 搜尋、線上介面模擬、抗飽和）。 |

---

## 演算法設計重點

1. **一階含管路延遲模型（FOPDT）**
   $$G(s) = \frac{K e^{-\theta_d s}}{\tau s + 1}$$
   以零階保持（ZOH）離散化並透過 `deque` FIFO 佇列明確模擬閥門開度在管路中的輸送延遲 $u(t - \theta_d)$，同時加入 AR(1) 漂移與隨機脈衝負載擾動。

2. **充分激勵區段自動偵測（Persistent Excitation, PE）**
   - 使用 $O(N)$ 前綴和（`np.cumsum`）進行多尺度滑動視窗掃描，即使面對 **8 小時（5,760 筆 @ 5 秒）** 的歷史資料也能在數十毫秒內完成。
   - 以 `diff(y)` 的 MAD 穩健估測雜訊變異數，綜合衡量 `SNR`、輸入變異數、`RMS(Δu)`、動作比例與總能量覆蓋率，自動裁掉靜止／平穩的閒置時段，鎖定資訊最豐富的閉迴路激勵區間。

3. **帶硬限制的閉迴路 IV-VRFT（Box-Constrained QP）**
   - 以 **Variable-Projection Output-Error（OE）** 搜尋估測整數延遲 $\hat{d}$、時間常數 $\hat{\tau}$ 與直流增益 $\hat{K}$。
   - 以設定值 `r` 建立無雜訊工具變數（Instrumental Variables），消除閉迴路量測雜訊偏差。
   - 透過列舉 3D Box 的 Active-Set 面精確求解凸二次規劃：
     $$\min_{\theta} \;\tfrac{1}{2}\theta^T H \theta - g^T \theta \quad \text{s.t.} \quad \theta_{\text{low}} \le \theta \le \theta_{\text{high}}$$
     確保輸出嚴格落在使用者指定的 `[Kp, Ki, Kd]` 範圍內。
   - **積分項開關（I）與微分項（D）**：微分項常開；關閉積分項時強制 `Ki = 0`，直接最佳化 **PD 控制器**（且不需積分估測也能安全以 OE 增益計算 High Limit）。

4. **Output High Limit 自動推算**
   - 結合估測直流增益下的最高穩態閥門開度 $u_{ss,\max}$、訓練資料與 VRFT 重建開度的 98 百分位，並嚴格限制於 `bounds[3]`（`[HighLimit_high, HighLimit_low]`）範圍內。

---

## 安裝步驟

```powershell
python -m pip install -r requirements.txt
```

---

## Web 視覺化操作教學

1. 啟動伺服器（預設使用隨機 FOPDT 模擬模型）：
   ```powershell
   python server.py
   ```
2. 瀏覽器開啟：`http://127.0.0.1:8000`
3. 建議操作順序：
   - **1. 未知反應模型**：點擊「產生未知模型」（可選填 Seed 或點擊「顯示真實參數」核對）。
   - **2. VRFT 參數最佳化**：
     - 預設為 **PD（I 關 / D 開）**；勾選「**啟用積分項 (I)**」可切換為 **PID（I 開 / D 開）**。
     - 保持「**自動尋找充分激勵區段 (PE)**」勾選。
     - 可在 **Constraints** 區設定 `Kp / Ki / Kd / HighLimit` 的上下限。
     - 點擊「**執行 VRFT 最佳化**」。
   - **Before vs After 對比分頁**：檢視同一未知模型與相同擾動序列下調整前後的響應與 KPI 改善幅度。
   - **Training Data 分頁**：檢視歷史閉迴路資料與**綠色底色標示的 PE 自動選取區段**。
   - **Live Gym 模擬分頁**：點擊「**開始模擬**」，可即時切換開迴路手動 / 調整前 PID / VRFT PID、觀察管路延遲 FIFO 佇列與注入正負擾動。

---

## 直接 `import` Python API（使用自己的資料）

`vrft_tuner.py` 提供可直接匯入的 `vrft_tune` 函式，完全支援 `numpy.ndarray` 與硬限制 `bounds`：

```python
import numpy as np
from vrft_tuner import vrft_tune

# 範例：帶入自己的閉迴路資料 y, u (以及選填設定值 r)
y = np.load("my_pv.npy")   # 1D np.ndarray: 過程量測值
u = np.load("my_mv.npy")   # 1D np.ndarray: 控制器閥門輸出
r = np.load("my_sp.npy")   # 選填: 設定值，提供時自動啟用抗雜訊 IV-VRFT

# bounds schema:
# [[kp_low, kp_limit],
#  [ki_low, ki_limit],
#  [kd_low, kd_limit],
#  [HighLimit_high, HighLimit_low]]
bounds = [
    [0.1, 2.0],    # Kp 範圍
    [0.0, 0.25],   # Ki 範圍
    [0.05, 1.0],   # Kd 範圍（D 項常開）
    [85.0, 45.0],  # Output High Limit 上下限（支援 [high, low] 或 [low, high]）
]

result = vrft_tune(
    y=y,
    u=u,
    bounds=bounds,
    dt=5.0,                      # 取樣週期（秒）；線上 5 秒資料填 5.0
    r=r,                         # 無設定值可填 None
    allow_integral=False,        # False = PD (I 關, D 開)；True = PID (I 開, D 開)
    select_excited_window=True,  # 自動尋找充分激勵區段再計算 VRFT
)

print("Kp:", result["kp"])
print("Ki:", result["ki"])
print("Kd:", result["kd"])
print("Output High Limit:", result["output_high_limit"])
print("PE Window:", result["excitation"]["start_time"], "~", result["excitation"]["end_time"], "s")
print("Fit R²:", result["diagnostics"]["vrft_fit_r2"])
```

---

## 串接線上即時資料（每 5 秒）與前 8 小時歷史資料

透過 **[data_interface.py](file:///e:/vrft/data_interface.py)** 只需實作一個繼承 `PlantDataInterface`（或 `OnlinePlantInterface`）的類別，覆寫 3 個方法，即可在不改動 VRFT／PID／前端程式碼的情況下切換為線上系統：

```python
# 檔案範例: my_online_adapter.py
import time
from data_interface import OnlinePlantInterface

class MyPlantInterface(OnlinePlantInterface):
    def __init__(self, dt: float = 5.0, lookback_hours: float = 8.0):
        super().__init__(dt=dt, lookback_hours=lookback_hours, name="my_dcs_5s")
        # 在此初始化你的 OPC-UA / Modbus / SQL / InfluxDB / REST client

    def fetch_historical_closed_loop(self, lookback_hours: float = 8.0, **kwargs):
        # 查詢前 8 小時 (lookback_hours=8.0, dt=5.0s -> 約 5,760 筆) 的閉迴路資料
        rows = my_historian_query(hours=lookback_hours, step_sec=self.dt)
        return {
            "dt": self.dt,
            "t": rows["t"],          # 可選
            "r": rows["sp"],         # 建議提供以啟用 IV-VRFT
            "y": rows["pv"],         # 必填
            "u": rows["mv"],         # 必填
            "n_samples": len(rows["pv"]),
        }

    def read_live_measurement(self):
        # 每 5 秒讀取一次目前線上 PV（與選填 SP）
        pv, sp = my_plc_read()
        return {"y": float(pv), "sp": float(sp), "timestamp": time.time()}

    def write_pid_output(self, u: float, pid_params=None, **kwargs):
        # 每 5 秒將計算出的開度 u（與可選的 VRFT PID 參數）寫回現場系統
        my_plc_write_valve(float(u))
        return {"ok": True, "u_written": float(u)}
```

### 方式 A：搭配 Web 儀表板即時啟動

```powershell
python server.py --provider my_online_adapter:MyPlantInterface --dt 5.0 --lookback-hours 8.0
```

（也可先用內建的 8 小時模擬範例測試介面：`python server.py --provider data_interface:ExampleOnlinePlantInterface --dt 5.0 --lookback-hours 8.0`）

### 方式 B：無介面（Headless）背景執行每 5 秒迴圈

```python
from data_interface import OnlineControlLoop
from my_online_adapter import MyPlantInterface

iface = MyPlantInterface(dt=5.0, lookback_hours=8.0)
loop = OnlineControlLoop(iface)

# 1. 拉取前 8 小時歷史資料，自動尋找 PE 區段並執行 VRFT
bounds = [[0.1, 2.0], [0.0, 0.25], [0.05, 1.0], [85.0, 45.0]]
res = loop.tune_from_history(bounds=bounds, lookback_hours=8.0, allow_integral=False)
print("Tuned:", res["kp"], res["ki"], res["kd"], "HighLimit:", res["output_high_limit"])

# 2. 每 5 秒執行一次讀取 PV -> 計算 PD/PID -> 輸出閥門開度
loop.run_forever(setpoint_fn=lambda: 50.0, poll_interval_sec=5.0)
```

---

## 執行自動化驗證測試

```powershell
python test_vrft_pipeline.py
```

測試涵蓋：
1. 管路延遲 FIFO 精確度
2. 10 組隨機種子 PD（I 關 / D 開）與 PID（I 開 / D 開）調教與 PE 裁切
3. 直接 `import vrft_tune(y, u, bounds)` 的硬限制驗證
4. 8 小時（5,760 筆 @ 5 秒）模擬歷史資料 PE 自動搜尋
5. `OnlinePlantInterface` + `OnlineControlLoop` 5 秒迴圈整合測試
6. PID 抗飽和與 PD（`Ki = 0`）行為驗證
