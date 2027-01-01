---
title: 基於 YOLOv5 之人臉口罩佩戴檢測系統 Face Mas

---

YOLOv5 之人臉口罩佩戴檢測系統

報告名稱	基於 YOLOv5  System 
開發語言	Python
深度學習框架	PyTorch
目標偵測模型	YOLOv5s
開發平台	Google Colab
資料集平台	Roboflow Universe
訓練輪數	100 Epochs
作者	黃勝揚
學號	11215017
課程名稱	人工智慧
目錄
研究摘要
研究背景與動機
相關技術介紹
系統設計與架構
資料集準備
模型訓練與實作
實驗結果與分析
實際檢測成果
結論與未來展望
專案檔案結構
執行方式
參考資料
一、研究摘要

本專題旨在利用深度學習及電腦視覺技術，建立一套基於 YOLOv5 的人臉口罩佩戴檢測系統。

本研究使用 Google Colab 作為雲端開發及訓練平台，搭配 Python、PyTorch 及 YOLOv5s 模型進行訓練。透過 Roboflow Universe 公開資料集，取得人臉口罩相關影像及標註資料，並將偵測目標分為兩種類別，分別為正確佩戴口罩（with_mask）及未佩戴口罩（without_mask）。

本次實驗使用 YOLOv5s 預訓練模型進行遷移學習，完成 100 個 Epochs 訓練，總訓練時間約為 0.892 小時。

模型在 400 張驗證圖片上取得以下結果：

Precision：99.6%
Recall：99.7%
mAP@0.5：99.3%
mAP@0.5:0.95：76.7%

實驗結果顯示，本模型在本次驗證資料上具有良好的口罩目標偵測能力。

關鍵字： YOLOv5、深度學習、口罩檢測、目標偵測、電腦視覺、Python。

二、研究背景與動機
2.1 研究背景

近年來，人工智慧技術快速發展，深度學習已廣泛應用於影像辨識、人臉辨識、自動駕駛及智慧監控等領域。

其中，電腦視覺技術能夠讓電腦從影像中辨識物件的位置、種類及特徵。

傳統人工檢查方式需要投入大量人力，而利用深度學習模型，可以透過影像自動辨識特定目標，提高檢測效率。

因此，本專題選擇人臉口罩佩戴檢測作為研究主題，利用 YOLOv5 建立自動化目標偵測系統。

2.2 研究動機

本研究希望透過實際操作，了解深度學習模型的訓練流程，以及目標偵測技術在實際生活中的應用。

此外，Google Colab 提供雲端 GPU 運算環境，可以降低本地電腦硬體需求，讓初學者也能進行深度學習模型訓練。

2.3 研究目的

本專題主要研究目的如下：

了解人工智慧與深度學習的基本原理。
學習 YOLOv5 目標偵測模型的使用方式。
收集並整理人臉口罩檢測資料集。
建立 Google Colab 模型訓練環境。
訓練戴口罩與未戴口罩兩種類別。
使用測試圖片驗證模型檢測能力。
分析 Precision、Recall 及 mAP 等評估指標。
2.4 研究範圍

本專題主要針對影像中的人臉口罩佩戴狀態進行目標偵測。

類別編號	英文名稱	中文名稱
0	with_mask	戴口罩
1	without_mask	未戴口罩

本研究不包含醫療診斷，也不將模型預測結果視為個人健康狀態的判斷依據。

三、相關技術介紹
3.1 人工智慧（Artificial Intelligence）

人工智慧是透過電腦系統模擬人類部分智慧能力的技術，包含學習、推理、辨識及決策等功能。

3.2 深度學習（Deep Learning）

深度學習是機器學習的一種方法，透過多層神經網路學習大量資料中的特徵，常應用於影像分類、物件偵測及語音辨識。

3.3 卷積神經網路（CNN）

卷積神經網路（Convolutional Neural Network）是常見的影像處理深度學習架構。

CNN 能夠透過卷積運算提取影像中的邊緣、紋理及形狀等特徵，協助模型辨識不同物件。

3.4 YOLOv5

YOLO（You Only Look Once）是一種單階段目標偵測方法，能夠在一次模型推論過程中預測物件的位置及類別。

YOLOv5 的主要架構包含：

Backbone： 負責提取影像特徵。
Neck： 負責融合不同層級的特徵。
Head： 負責預測物件類別與邊界框。

本研究使用 YOLOv5s 作為主要訓練模型。

3.5 YOLOv5s 模型選擇原因

YOLOv5s 屬於 YOLOv5 系列中較輕量的模型，具有模型規模較小、運算需求相對較低的特性。

因此，本研究選擇 YOLOv5s 作為初學者實作及課程專題的主要訓練模型。

四、系統設計與架構
4.1 系統架構

本系統主要分為五個階段：

資料集收集。
資料整理及標註。
YOLOv5 模型訓練。
模型驗證。
影像檢測及結果輸出。
4.2 系統流程圖
mermaid
flowchart TD
    A[收集口罩影像資料集] --> B[資料整理與標註]
    B --> C[建立 Google Colab 環境]
    C --> D[載入 YOLOv5s 預訓練模型]
    D --> E[設定訓練參數]
    E --> F[執行模型訓練]
    F --> G[模型驗證]
    G --> H[輸入測試圖片]
    H --> I[口罩目標偵測]
    I --> J[輸出檢測結果]

4.3 系統功能
功能	說明
資料集管理	載入訓練及驗證圖片
模型訓練	使用 YOLOv5s 進行訓練
口罩辨識	判斷戴口罩及未戴口罩
目標定位	使用邊界框標示目標位置
信心分數	顯示模型預測信心分數
結果儲存	儲存模型及檢測圖片
五、資料集準備
5.1 資料集來源

本研究使用 Roboflow Universe 公開資料集作為口罩檢測影像來源。

資料集採用 YOLOv5 PyTorch 格式下載，包含影像資料及對應的 TXT 標註檔案。

資料集來源：

Roboflow Universe - Face Mask Detection

授權資訊：資料集頁面標示 CC BY 4.0，使用時應依照授權要求註明作者及來源。

5.2 資料集分類

本研究將資料集分為三個部分：

Training Set：模型訓練資料。
Validation Set：模型驗證資料。
Test Set：模型測試資料。

資料數量：

資料集	圖片數量
Training	[待填寫]
Validation	400
Testing	[待填寫]
Total	[待填寫]

注意：400 張是本次驗證輸出所顯示的圖片數量，不代表全部資料集的圖片總數。

5.3 標註格式

本研究使用 YOLO 格式標註。

每筆標註包含五個欄位：

text
class_id center_x center_y width height


其中：

class_id：物件類別編號。
center_x：邊界框中心點 X 座標。
center_y：邊界框中心點 Y 座標。
width：邊界框寬度。
height：邊界框高度。

座標及寬高使用 0 至 1 之間的正規化數值。

六、模型訓練與實作
6.1 實驗環境
項目	使用工具
雲端平台	Google Colab
程式語言	Python
深度學習框架	PyTorch
目標偵測模型	YOLOv5s
影像處理工具	OpenCV
資料集平台	Roboflow Universe
GPU	[依實際環境填寫]
6.2 模型訓練參數

本研究實際使用以下訓練設定：

參數	設定
Model	YOLOv5s
Image Size	640
Batch Size	16
Epochs	100
Number of Classes	2
Pretrained Weights	yolov5s.pt
Training Time	0.892 hours
6.3 模型訓練程式

以下為本專題使用的 YOLOv5 訓練指令：

python
%cd /content/yolov5

!python train.py \
--img 640 \
--batch 16 \
--epochs 100 \
--data mask.yaml \
--weights yolov5s.pt \
--device 0 \
--workers 2 \
--project runs/train \
--name mask_detection

6.4 模型訓練過程

本研究使用 YOLOv5 提供的 train.py 執行模型訓練。

訓練過程中，模型會根據輸入圖片及標註資料調整權重，並透過驗證資料觀察模型的學習效果。

訓練完成後，系統成功產生：

best.pt：驗證過程中表現最佳的模型。
last.pt：最後一輪訓練的模型。
results.png：訓練與驗證曲線。
confusion_matrix.png：混淆矩陣。
七、實驗結果與分析
7.1 模型訓練成果

本研究使用 YOLOv5s 預訓練模型進行遷移學習，完成 100 個 Epochs 訓練。

總訓練時間約為 0.892 小時。

模型訓練完成後，成功儲存 best.pt 及 last.pt，並進行驗證。

7.2 整體模型評估

本次模型使用 400 張驗證圖片進行評估，驗證資料共包含 400 個標註目標。

評估指標	實驗結果
Precision	0.996
Recall	0.997
mAP@0.5	0.993
mAP@0.5:0.95	0.767
7.3 各類別評估結果
類別	Images	Instances	Precision	Recall	mAP@0.5	mAP@0.5:0.95
with_mask	400	214	0.998	1.000	0.995	0.767
without_mask	400	186	0.994	0.995	0.990	0.767
Overall	400	400	0.996	0.997	0.993	0.767
7.4 評估指標說明
Precision（精確率）

表示模型預測為正確目標的結果中，實際正確的比例。

Recall（召回率）

表示所有實際存在的目標中，模型成功偵測的比例。

mAP@0.5

表示在 IoU 閾值為 0.5 時，所有類別平均精度的平均值。

mAP@0.5:0.95

表示在多個 IoU 閾值下計算的平均精度，能夠更嚴格地評估目標定位能力。

7.5 實驗結果分析

根據本次驗證結果：

整體 Precision 達到 0.996。
整體 Recall 達到 0.997。
整體 mAP@0.5 達到 0.993。
with_mask 類別的 mAP@0.5 為 0.995。
without_mask 類別的 mAP@0.5 為 0.990。

兩種類別的 mAP@0.5 均達到 0.99 以上，顯示模型在本次驗證資料中具有良好的辨識表現。

然而，mAP@0.5:0.95 為 0.767，與 mAP@0.5 存在差距，表示在更嚴格的邊界框定位標準下，模型仍有改善空間。

另外，驗證集結果不代表模型在所有真實環境下都能達到相同表現，仍需要透過獨立測試資料及不同環境進一步評估。

7.6 模型儲存結果

訓練完成後，YOLOv5 自動儲存兩種模型權重：

text
runs/train/mask_detection/weights/
├── best.pt
└── last.pt


本研究選擇 best.pt 作為後續影像檢測使用的模型權重。

八、實際檢測成果
8.1 戴口罩檢測

!With Mask Detection

圖 8-1：戴口罩檢測結果。

本系統透過 YOLOv5 模型辨識影像中的戴口罩目標，並使用邊界框標示偵測位置。

8.2 未戴口罩檢測

!Without Mask Detection

圖 8-2：未戴口罩檢測結果。

本系統可以辨識未戴口罩的目標，並顯示預測類別及信心分數。

8.3 訓練曲線

!Training Results

圖 8-3：YOLOv5 模型訓練曲線。

8.4 混淆矩陣

!Confusion Matrix

圖 8-4：模型混淆矩陣。

九、結論與未來展望
9.1 研究結論

本專題使用 YOLOv5 建立人臉口罩佩戴檢測系統，完成資料集準備、模型訓練、模型驗證及影像檢測等流程。

透過 Google Colab 的雲端 GPU 環境，降低本地硬體設備需求，並實際了解深度學習模型的建立與應用方式。

本次實驗成功完成 100 個 Epochs 訓練，在 400 張驗證圖片上取得 0.993 的 mAP@0.5，達成原先設定的兩種類別目標偵測任務。

9.2 研究限制

本系統仍存在以下限制：

模型表現會受到資料集數量及品質影響。
光線不足可能降低影像辨識效果。
人臉角度及遮擋可能影響偵測結果。
模型對訓練資料中較少出現的情況可能辨識不佳。
驗證集表現不一定能完全代表真實環境中的檢測能力。
9.3 未來改進方向

未來可考慮以下改進方式：

增加不同環境及角度的訓練影像。
改善資料集的類別平衡。
比較 YOLOv5 不同模型的效能。
加入即時攝影機影像偵測功能。
建立圖形化操作介面。
使用獨立測試資料評估模型泛化能力。
十、專案檔案結構

本專題 GitHub Repository 建議採用以下結構：

text
YOLOv5-Face-Mask-Detection/
│
├── README.md
│
├── FINAL_REPORT.md
│
├── notebook/
│   └── mask_detection.ipynb
│
├── dataset/
│   └── README.md
│
├── weights/
│   └── README.md
│
├── results/
│   ├── results.png
│   ├── confusion_matrix.png
│   ├── PR_curve.png
│   ├── F1_curve.png
│   ├── P_curve.png
│   └── R_curve.png
│
└── detection_images/
    ├── with_mask.jpg
    └── without_mask.jpg


說明：

README.md：專案介紹。
FINAL_REPORT.md：期末專題完整報告。
notebook：Colab 訓練程式。
dataset：資料集來源與使用說明。
weights：模型權重下載說明。
results：模型訓練與評估結果。
detection_images：實際口罩檢測圖片。
十一、執行方式
11.1 建立 Google Colab 環境

開啟 Google Colab：

https://colab.research.google.com/

選擇 GPU 執行環境（如果可用）。

11.2 複製 YOLOv5 專案
bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5

11.3 安裝依賴套件
bash
pip install -r requirements.txt

11.4 執行模型訓練
bash
python train.py \
--img 640 \
--batch 16 \
--epochs 100 \
--data mask.yaml \
--weights yolov5s.pt \
--device 0 \
--workers 2 \
--project runs/train \
--name mask_detection

11.5 執行影像檢測
bash
python detect.py \
--weights runs/train/mask_detection/weights/best.pt \
--source test/images \
--img 640 \
--conf 0.25


注意：執行前需要先準備正確的資料集目錄及 mask.yaml。

十二、參考資料
Ultralytics. YOLOv5 GitHub Repository.
https://github.com/ultralytics/yolov5
PyTorch Official Documentation.
https://pytorch.org/docs/
Google Colab Official Website.
https://colab.research.google.com/
Roboflow Universe - Face Mask Detection Dataset.
https://universe.roboflow.com/capstone-or99t/face-mask-h9rj9
Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection.
https://arxiv.org/abs/1506.02640
附錄：專題成果

本專題主要成果如下：

完成 YOLOv5s 口罩檢測模型訓練。
完成 100 個 Epochs。
整體 Precision：99.6%。
整體 Recall：99.7%。
整體 mAP@0.5：99.3%。
成功儲存 best.pt 模型權重。
完成戴口罩及未戴口罩兩種類別辨識。

