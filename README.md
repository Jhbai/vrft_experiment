# 雙邊酸鹼 pH Gap Control（含 Deadband）— VRFT 調教與管路延遲模擬平台

針對 **雙輸入酸鹼中和 pH 製程（FOPDT + 獨立管路延遲）** 設計的 **Gap Control（死區控制）** 與 **雙邊 IV-VRFT** 參數最佳化平台。

- **`y`**：pH 值（`0.0 ~ 14.0`，中性基準 `7.0`）
- **`ua`（酸閥，Acid）**：對 pH 為 **負向作用**（加酸使 pH 下降），搭配 **高設定值 `SP_acid`**（預設 `7.5`）
- **`ub`（鹼閥，Base）**：對 pH 為 **正向作用**（加鹼使 pH 上升），搭配 **低設定值 `SP_base`**（預設 `6.5`）
- **Deadband（死區 `[SP_base, SP_acid]`）**：當 pH 落在死區內時兩閥關閉，並具備互斥連鎖（Mutual-Exclusion Interlock）避免酸鹼同時對打。

---

## 檔案架構

| 檔案 | 功能說明 |
| --- | --- |
| `plant_env.py` | 雙邊未知 pH 一階延遲模型（`UnknownPHPlant` / `DualFOPDTParams`）、Gym 環境（`ProcessGymEnv`）與 5 階段閉迴路資料產生器（含靜止死區、酸激勵區、鹼激勵區）。 |
| `pid_controller.py` | 離散 `PIDController`（含 `Ki = 0` 純 PD 與 Anti-Windup）及 `DualGapPIDController`（雙邊 Gap Control + 死區互斥連鎖 + `compute_gap_kpis`）。 |
| `vrft_tuner.py` | 雙邊 **IV-VRFT** 最佳化器（`DualVRFTTuner`）、交叉通道純度感知 **PE 激勵區段偵測**、**8 列硬限制 Box-Constrained QP**，與可直接 `import` 的 `vrft_tune(y, ua, ub, bounds, ...)`。 |
| `data_interface.py` | 可插拔資料介面：`SimulatedPlantInterface`（預設雙邊隨機模擬）、`OnlinePlantInterface`（線上每 5 秒讀寫 + 前 8 小時歷史資料）、`ExampleOnlinePlantInterface`、`OnlineControlLoop`。 |
| `server.py` | HTTP 後端伺服器，支援 `--provider` 一鍵切換模擬或線上資料來源。 |
| `index.html` | 雙邊酸鹼 Gap Control 互動儀表板（原生 HTML5 Canvas，無外部 CDN 依賴）。 |
| `local.py` | **離線桌面版模擬工具（PyQt5）**：無需網路／HTTP 通訊、不接真實資料，供本地進行雙邊 Gap Control 與 PD/PID-VRFT 模擬測試。 |
| `requirements.txt` | Python 套件清單（`numpy>=1.26.0`、`PyQt5>=5.15.0`）。 |
| `test_vrft_pipeline.py` | 雙邊自動化驗證測試套件。 |

---

## 安裝環境

```powershell
python -m pip install -r requirements.txt
```

---

## 演算法與控制設計

1. **雙通道含獨立管路延遲 pH 模型**
   $$G_a(s) = \frac{-K_a e^{-\theta_a s}}{\tau_a s + 1} \quad (\text{酸，負向}), \qquad G_b(s) = \frac{+K_b e^{-\theta_b s}}{\tau_b s + 1} \quad (\text{鹼，正向})$$
   兩條加藥管線各自維護獨立的 FIFO 延遲佇列，並加入 AR(1) 漂移與正負鹼性／酸性進水衝擊擾動。

2. **雙邊 Gap Control（Deadband + 互斥連鎖）**
   - 酸控制器（Reverse-Acting）：當 $pH > SP_{\text{acid}}$ 時誤差 $e_a = pH - SP_{\text{acid}} > 0$，開啟酸閥 $u_a$。
   - 鹼控制器（Direct-Acting）：當 $pH < SP_{\text{base}}$ 時誤差 $e_b = SP_{\text{base}} - pH > 0$，開啟鹼閥 $u_b$。
   - 互斥連鎖：以中點 $m = (SP_{\text{acid}} + SP_{\text{base}})/2$ 為界，`pH < m` 強制關閉酸閥並清空酸積分；`pH > m` 強制關閉鹼閥並清空鹼積分。PD 模式（`Ki = 0`）於死區內兩閥完全歸零。

3. **交叉通道純度感知 PE 激勵區段偵測**
   - 使用 $O(N)$ 前綴和（`np.cumsum`）掃描整段歷史資料（8 小時 / 5,760 筆 @ 5 秒僅需數毫秒）。
   - 搜尋 **酸端（Acid）PE** 時會懲罰鹼閥 `ub` 正在動作的區段；搜尋 **鹼端（Base）PE** 時會懲罰酸閥 `ua` 正在動作的區段，避免酸鹼互相干擾。

4. **符號翻轉與 8 列硬限制 IV-VRFT**
   - **酸端**：內部轉換 $y_{\text{acid}} = 14 - y$（使 $u_a \to y_{\text{acid}}$ 為正向增益），帶入 `bounds[0:4]`。
   - **鹼端**：直接使用 $y_{\text{base}} = y$，帶入 `bounds[4:8]`。
   - 兩邊各自提供獨立的 **積分項（I）開關（微分項 D 常開）**，並以 2D（PD）/ 3D（PID）Active-Set Box-QP 嚴格限制 `(Kp, Ki, Kd)` 與 `HighLimit`。
   - **直流偏移量去除（DC Offset Removal）**：前濾波前先對 `(u, y, r)` 去均值，並於 burn-in 後對回歸矩陣做 **Frisch-Waugh-Lovell 中心化**，徹底消除固定偏壓／直流偏移對參數的影響。
   - **同時間點 1-step 對齊**：模擬 `generate_closed_loop_data()` 在 `env.step()` 前記錄 `y[k]`，確保模擬與真實線上 5 秒資料的 `(y[k], ua[k], ub[k])` 時間戳定義一致。

5. **PD-VRFT 理論推導：容許偏移量乘數 $\mu$ 與安全範圍（`compute_pd_mu_bounds`）**
   - 當 `allow_integral=False`（PD 模式）時，目標只需將 pH 壓入規範內，可容許穩態偏移 $1 - \mu$，因此參考模型改為：
     $$M_\mu(z) = \mu \cdot M_1(z)$$
   - 由 FOPDT 系統 $G(s) = \frac{K e^{-\theta s}}{\tau s + 1}$ 的 Nyquist 相位交越條件 $\arctan(r x) + x = \pi$（$r = \tau/\theta,\; x = \omega_u\theta$）精確求得臨界迴路增益 $L_u = \sqrt{1 + (r x)^2}$：
     - **安全上限 $\mu_{\max}$**（最小增益餘裕 $\text{GM}_{\min} = 2.0$）：$L_{\max} = L_u/2.0 \implies \mu_{\max} = \frac{L_{\max}}{1 + L_{\max}}$
     - **安全下限 $\mu_{\min}$**（最大增益餘裕 $\text{GM}_{\max} = 8.0$）：$L_{\min} = \max(0.35, L_u/8.0) \implies \mu_{\min} = \frac{L_{\min}}{1 + L_{\min}}$
     - **自動建議 $\mu_{\text{auto}}$**（平衡增益餘裕 $\text{GM}^* = 3.2$）：$L^* = L_u/3.2 \implies \mu_{\text{auto}} = \frac{L^*}{1 + L^*}$
   - **與 $\tau$ 的閉迴路時間常數關係**：匹配 P/PD 極點 $\frac{\tau}{1 + L} = (1 - \mu)\tau$，並保留延遲安全下限：
     $$\tau_m = \max\big((1 - \mu)\hat{\tau},\; 0.95\hat{\theta},\; 2\,dt\big)$$

6. **用藥面積評估指標（Dosing Area）**
   - 在進水擾動圖下方與 Before/After 對比分頁中，即時積分酸閥與鹼閥面積：
     $$A_{\text{acid}}(t) = \int_0^t u_a(\tau)\,d\tau, \qquad A_{\text{base}}(t) = \int_0^t u_b(\tau)\,d\tau, \qquad A_{\text{total}} = A_{\text{acid}} + A_{\text{base}}$$
     單位 `%·s`，直接用來評估調整前後的酸鹼用藥量。

7. **品質守門員與 `HighLimit` 估測規則**
   - PE 搜尋支援多延遲（lag）正交叉相關，避免長延遲誤殺，並在邊界裁切後重算 `snr_y` / `u_std` / `active_ratio`。
   - 若 OE 辨識退回預設值、激勵不足或 `R²` 低於門檻，回傳 `is_valid=False` 與 `invalid_reasons`。
   - 當 `Ki` 撞到上下限或處於 PD 模式時，停用 `k_vrft` 直接採用 `k_oe`，並以 `u_ss_design` 與實測 `u` 的 98 百分位估算 `Output High Limit`（移除開迴路模擬高估）。

---

## 離線桌面版操作教學（PyQt5 `local.py`）

若在**無法進行網路／HTTP 通訊**的環境下，或只想快速做純本地模擬測試（不接真實線上資料），可直接執行 [local.py](file:///e:/vrft/local.py)：

```powershell
python -m pip install -r requirements.txt
python local.py
```

### 與 Web 版（`server.py` + `index.html`）的差異
- **核心邏輯完全相同**：`local.py` 直接呼叫未更動的 `plant_env.py`、`pid_controller.py` 與 `vrft_tuner.py`。
- **功能完整保留**：包含雙邊未知 pH 模型、顯示真實參數、Acid/Base 獨立積分開關（PD 預設 / PID）、`Auto PD μ` 安全範圍推導、8 列硬限制 `bounds`、自動 PE 區段偵測、雙管路延遲 FIFO 顯示、Deadband 帶狀圖、進水 pH 擾動注入、**累積用藥面積評估（`∫ua dt` / `∫ub dt`）** 以及 Before/After 對比表與圖表。
- **使用場景建議**：
  - 無網路／單機離線測試模擬 → 使用 **`python local.py`**
  - 需要瀏覽器互動、遠端檢視或串接真實線上 5 秒／8 小時資料 → 使用 **`python server.py`**

---

## Web 視覺化操作教學

1. 啟動伺服器（預設隨機雙邊 pH 模擬模型）：
   ```powershell
   python server.py
   ```
   （若要測試內建 8 小時 / 5 秒線上介面範例：
   `python server.py --provider data_interface:ExampleOnlinePlantInterface --dt 5.0 --lookback-hours 8.0`）

2. 瀏覽器開啟：`http://127.0.0.1:8000`

3. 操作步驟：
   - **Step 1**：點擊「**產生雙邊模型**」（可選填 Seed 或點擊「顯示真實參數」核對酸鹼各自的正負增益、時間常數與管路延遲）。
   - **Step 2**：
     - 可分別勾選酸端／鹼端的「**積分 (I)**」（預設關閉 = PD，D 常開）。
     - 在 **Constraints** 格子直接調整兩邊 `Kp / Ki / Kd / HL` 上下限。
     - 點擊「**執行雙邊 VRFT 最佳化**」。
   - **Before vs After 對比分頁**：檢視相同鹼性／酸性擾動與 Deadband 下，調整前後的 `Gap IAE`、`Gap RMSE`、Deadband 內時間比例與雙閥門開度。
   - **Training Data 分頁**：檢視訓練資料，**粉紅色區塊 = Acid PE 自動選取區段**、**藍色區塊 = Base PE 自動選取區段**。
   - **Live Gap Control 分頁**：點擊「**開始模擬**」，可即時調整 `Acid SP（高）` / `Base SP（低）`、切換開迴路手動雙閥門（`ua`, `ub`）、觀察雙管路延遲佇列，並可注入 **`+鹼性擾動 (+2.5 pH)`** 或 **`-酸性擾動 (-2.5 pH)`**。

---

## 直接 `import` Python API（`vrft_tune`）

```python
import numpy as np
from vrft_tuner import vrft_tune

y  = np.load("ph.npy")       # 1D np.ndarray: pH 量測值
ua = np.load("u_acid.npy")   # 1D np.ndarray: 酸閥開度 (對 pH 負向)
ub = np.load("u_base.npy")   # 1D np.ndarray: 鹼閥開度 (對 pH 正向)

# 8 列硬限制 bounds（每組支援 [low, high] 或 [high, low]）
bounds = [
    [0.5, 25.0],   # [akp_low, akp_high]
    [0.0, 2.0],    # [aki_low, aki_high]
    [0.0, 8.0],    # [akd_low, akd_high]
    [40.0, 90.0],  # [ahighlimit_low, ahighlimit_high]
    [0.5, 25.0],   # [bkp_low, bkp_high]
    [0.0, 2.0],    # [bki_low, bki_high]
    [0.0, 8.0],    # [bkd_low, bkd_high]
    [40.0, 90.0],  # [bhighlimit_low, bhighlimit_high]
]

res = vrft_tune(
    y=y,
    ua=ua,
    ub=ub,
    bounds=bounds,
    dt=5.0,                      # 取樣週期（秒）；線上 5 秒資料填 5.0
    sp_acid=7.5,                 # 酸 SP（高）
    sp_base=6.5,                 # 鹼 SP（低）
    ra=None,                     # 選填：酸 SP 歷史序列（啟用 IV-VRFT）
    rb=None,                     # 選填：鹼 SP 歷史序列（啟用 IV-VRFT）
    tau_m_acid=None,             # 選填；PD 模式預設 max((1-μ)τ, 0.95θ)
    tau_m_base=None,
    pd_dc_gain_acid=None,        # 選填；None 依 τ/θ 自動求 μ，手動指定時會限制在安全範圍 [μ_min, μ_max]
    pd_dc_gain_base=None,
    allow_integral_acid=False,   # False = 酸 PD (I關/D開)；True = 酸 PID
    allow_integral_base=False,   # False = 鹼 PD (I關/D開)；True = 鹼 PID
    select_excited_window=True,  # 自動偵測酸／鹼各自最純淨的 PE 區段
)

print("Acid:", res["acid"]["kp"], res["acid"]["ki"], res["acid"]["kd"], "HL:", res["acid"]["output_high_limit"], "valid:", res["acid"]["is_valid"], "mu:", res["acid"]["pd_dc_gain"])
print("Base:", res["base"]["kp"], res["base"]["ki"], res["base"]["kd"], "HL:", res["base"]["output_high_limit"], "valid:", res["base"]["is_valid"], "mu:", res["base"]["pd_dc_gain"])
```

---

## 串接真實線上系統（每 5 秒讀寫 + 前 8 小時歷史資料）

繼承 [data_interface.py](file:///e:/vrft/data_interface.py) 的 `OnlinePlantInterface`，覆寫 3 個方法即可切換為真實系統：

```python
import time
from data_interface import OnlinePlantInterface, OnlineControlLoop

class MyPHPlantInterface(OnlinePlantInterface):
    def __init__(self, dt: float = 5.0, lookback_hours: float = 8.0):
        super().__init__(dt=dt, lookback_hours=lookback_hours, name="my_ph_dcs_5s")

    def fetch_historical_closed_loop(self, lookback_hours: float = 8.0, **kwargs):
        rows = query_historian(hours=lookback_hours, step_sec=self.dt)
        return {
            "dt": self.dt,
            "t": rows["t"],
            "y": rows["ph"],
            "ua": rows["u_acid"],
            "ub": rows["u_base"],
            "ra": rows.get("sp_acid"),  # 選填
            "rb": rows.get("sp_base"),  # 選填
            "sp_acid": 7.5,
            "sp_base": 6.5,
            "n_samples": len(rows["ph"]),
        }

    def read_live_measurement(self):
        return {"y": float(read_plc_ph()), "sp_acid": 7.5, "sp_base": 6.5, "timestamp": time.time()}

    def write_pid_output(self, ua: float, ub: float, pid_params=None, **kwargs):
        write_plc_valves(acid=float(ua), base=float(ub))
        return {"ok": True, "ua_written": float(ua), "ub_written": float(ub)}
```

- **搭配 Web 儀表板**：
  ```powershell
  python server.py --provider my_adapter:MyPHPlantInterface --dt 5.0 --lookback-hours 8.0
  ```
- **無介面每 5 秒背景執行**：
  ```python
  iface = MyPHPlantInterface(dt=5.0, lookback_hours=8.0)
  loop = OnlineControlLoop(iface)
  loop.tune_from_history(bounds=bounds, lookback_hours=8.0)
  loop.run_forever(sp_acid_fn=lambda: 7.5, sp_base_fn=lambda: 6.5, poll_interval_sec=5.0)
  ```

---

## 執行測試

```powershell
python test_vrft_pipeline.py
```
