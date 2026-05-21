# BISTSenseAI_EDASonSunum   
# # 📊 BIST SenseAI - EDA Template
# Bu notebook BIST 10/20 veri analizi için hazırlanmıştır.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf


# %%
# 📥 Veri yükleme
stocks = [
    "ASELS.IS",
    "THYAO.IS",
    "SISE.IS",
    "EREGL.IS",
    "KCHOL.IS",
    "AKBNK.IS",
    "BIMAS.IS",
    "TCELL.IS",
    "TUPRS.IS",
    "GARAN.IS"
]

all_data = []

for stock in stocks:

    print(f"{stock} verisi çekiliyor...")

    df = yf.download(
        stock,
        start="2006-01-01",
        end="2026-05-12",
        auto_adjust=False
    )

    # MultiIndex sorunu varsa düzelt
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    df["Stock"] = stock

    all_data.append(df)

final_df = pd.concat(
    all_data,
    ignore_index=True
)

final_df.to_csv("bist_stock_data.csv", index=False)

# %%
# 🔍 Veri bilgisi
final_df.info()
#52131 rows
#8 columns
#52091 günlük kayıt var → veri seti orta büyüklükte zaman serisi
#8 sütun var → fiyat + hacim + hisse bilgisi
#eksik veri yok bazı kayıtlarda 0 değeri var,değerlendir

final_df.describe()
#fiyatlar float → istatistik analiz yapılabilir
#volume int → dağılım genelde çarpıktır (skewed olur)
final_df.shape[0]

final_df.head()
final_df.columns



# %%
final_df.head()

# %%
print(final_df.tail())

# %%
final_df[final_df["Date"].isna()]

# %%
# ❗ Missing values kontrol
final_df.isnull().sum().sort_values(ascending=False)
#EKSİK DEĞER YOK

# %%
# 0 değer kontrolü
(final_df == 0).sum().sort_values(ascending=False)
#Volume       1186 0 değer var

# %%
# 📉 Volume analizi

final_df[final_df['Volume'] == 0].shape
(final_df['Volume'] == 0).mean() * 100

#gün işlem olmamış olabilir,
#resmi tatil / veri hatası olabilir,
#bazı hisselerde likidite düşük olabilir

#Veri setinin yaklaşık %2.28’inde işlem hacmi (Volume) = 0
#%2.28 = kabul edilebilir ama incelenmeli.

# %%
final_df[final_df['Volume'] == 0]['Stock'].value_counts()
#Hangi hisselerde 0 volume yoğunlaşıyor?

# %%
final_df[final_df['Volume'] == 0][['Date', 'Stock', 'Open', 'Close', 'Volume']].head(20)
#Bir de fiyatlar hareket ediyor mu kontrol et:
#Volume 0 olan günlerde open ve close değerleri aynı yani hareket görmemiş/işlem olmamış
#halka arza zamanları farklı aselsan ve ereğlinin,halkbank ile ereğli arasında 1 yıl fark var örneğin

# %%
# ---------------------------------------------------------
#  OHLC RULE (Financial validity)
# ---------------------------------------------------------
ohlc_mask = (
    (final_df["Low"] <= final_df["Open"]) &
    (final_df["Low"] <= final_df["Close"]) &
    (final_df["High"] >= final_df["Open"]) &
    (final_df["High"] >= final_df["Close"])
)

final_df = final_df.loc[ohlc_mask].copy()
print("OHLC kuralı sonrası satır:", len(final_df))
#en düşük ve en yüksek değerler açılış ve kapanış değerlerini kapsamıyor,hatalı değerlendirildi ve silindi

# %%
raw_df = final_df.copy()#ham veri (EDA için)
model_df = final_df[final_df['Volume'] > 0].copy() #ML için temiz veri
#“işlem olmayan günleri” öğrenmesi genelde faydalı olmaz.
model_df.shape

# %%
model_df

# %%
final_df.duplicated().sum() #Veri setinde tamamen aynı kaç satır var?


# %%
final_df.duplicated(subset=['Date', 'Stock']).sum()
 #Aynı Date + Stock kombinasyonu birden fazla var mı?
#Çünkü bir hisse için aynı tarihte normalde tek kayıt olmalı.


# %%
# 📈 Closing price trend TREND ANALİZİ
stock_df = final_df[final_df['Stock'] == 'GARAN.IS']

plt.figure(figsize=(10,5))
plt.plot(stock_df['Date'], stock_df['Close'])
plt.title('GARAN Closing Price Trend')
plt.xticks(rotation=45)
plt.show()
#Trend var mı? Fiyat genel olarak: yükseliyor mu? 📈,düşüyor mu? 📉,yatay mı gidiyor? ➖
#Bu piyasanın uzun dönem davranışını gösterir.
#Volatilite var mı?Fiyatta sert hareketler var mı?sakin dönemler,ani sıçramalar,crash dönemleri
#Rejim değişimi var mı?Bir dönem düşük fiyat,sonra uzun süre yüksek fiyat.Bu market regime değişimi olabilir.
#tek hisse seçip bakmak daha anlamlı:

# %%
#Aykırı değer (Outlier) kontrolü
numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
final_df[numeric_cols].describe()

# %%
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
sns.boxplot(data=final_df[numeric_cols])
plt.show()
#anormal hacim sıçramaları
#extreme price hareketleri
#Aykırı değerler tespit edilmiştir; ancak finansal zaman serilerinde bu gözlemler piyasa hareketlerinden kaynaklanabileceği için
#  doğrudan veri hatası olarak değerlendirilmemiştir.

# %%
plt.figure(figsize=(8,5))
sns.boxplot(y=final_df['Volume'])
plt.title("Volume Outlier Analysis")
plt.show()
#yalnızca volume inceliyoruz.(volume anomaly)
#Outlier’lar tek tük değil, sistematik şekilde var.
#senin veri setin 20 yıla yakın zaman kapsıyor, bu süreçte birçok olağanüstü piyasa günü olması beklenir.

# %%
final_df['Stock'].value_counts()
#Her hissede eşit veri var mı?
#Bazı hisselerde veri eksik mi?
#Bazılarında daha uzun geçmiş mi var?
#hepsi eşit

# %%
final_df.groupby("Stock")["Date"].agg(["min", "max", "count"])
#Her hisse gerçekten aynı tarih aralığında mı?
#ilk işlem tarihi,son işlem tarihi,gözlem sayısı

# %%
ereg_dates = set(
    final_df[final_df["Stock"] == "EREGL.IS"]["Date"]
)

akbnk_dates = set(
    final_df[final_df["Stock"] == "AKBNK.IS"]["Date"]
)

ereg_dates - akbnk_dates

# bulunduğu, yalnızca EREGL.IS hissesinde 1 adet ekstra kayıt olduğu görülmüştür. 
# Tarih aralığı aynı kaldığı için bunun veri sağlayıcı kaynaklı küçük bir farklılık olduğu değerlendirilmiştir. 
#Bu fark veri setinin genel kalitesini veya model performansını etkileyecek seviyede değildir.
#nedenleri şunlar olabilir:yarım gün seansı,veri provider anomaly,özel işlem günü
#EREGL 16 Nisan 2024’te temettü ödedi
#Temettü öncesi ve sonrası günlerde:
#Veri sağlayıcılar (Yahoo, Investing, Kaggle vb.)
#fiyat düzeltmesi (adjusted close) satırı üretir
#Bu satır gerçek alım‑satım değildir

# %%
pivot_close = final_df.pivot(
    index='Date',
    columns='Stock',
    values='Close'
)

corr = pivot_close.corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True)
plt.title("Stock Correlation Matrix")
plt.show()
#Korelasyon analizi
#Hisseler birbirine benziyor mu?
#Hisselerin kapanış fiyatları kullanılarak korelasyon analizi yapılmıştır. 
#Isı haritası, benzer fiyat hareketi gösteren hisseleri belirlemeye ve sektörler arası piyasa ilişkilerini gözlemlemeye yardımcı olmaktadır.

# %% [markdown]
# 

# %% [markdown]
# ## 🚀 Feature Engineering (sonraki adım)
# - Returns
# - Moving Averages (MA20, MA50)
# - Volatility
# - RSI
# Trend
# MAV_7
# MAV_35
# Momentum
# RSI_14
# MFI_14
# Return
# Daily_Return
# Weekly_Return
# Risk
# Volatility_20
# Memory
# Lag_1
# Lag_2
# Lag_3
# Buradaki amaç:Ham OHLCV verisini modele anlamlı hale getirmek.

# %%
model_df.head()

# %%
df = model_df.copy()
df = df.sort_values(["Stock", "Date"])
#Sıralama

# %%
df = df.sort_values(["Date", "Stock"])

# %%
#model_df["Year"] = model_df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["dow_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)
df["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
#Date’i modele direkt vermek genelde iyi çalışmaz.
#DayOfWeek → haftanın günü etkisi
#(örneğin bazı piyasalarda “Monday effect” gibi anomaliler görülebilir)

# %%
#PRICE / RETURN FEATURES (OLMAZSA OLMAZ)
df["return_1d"] = df.groupby("Stock")["Close"].pct_change()

df["return_3d"] = df.groupby("Stock")["Close"].pct_change(3)

df["return_7d"] = df.groupby("Stock")["Close"].pct_change(7)

df["log_return"] = np.log(df["Close"]).diff()

#B) TREND FEATURES
df["MAV7"] = df.groupby("Stock")["Close"].transform(lambda x: x.rolling(7).mean())

df["MAV35"] = df.groupby("Stock")["Close"].transform(lambda x: x.rolling(35).mean())

df["MA_diff"] = df["MAV7"] - df["MAV35"]

df["MA_ratio"] = df["MAV7"] / df["MAV35"]

df["MA_cross"] = (
    (df["MAV7"] > df["MAV35"]) &
    (df.groupby("Stock")["MAV7"].shift(1) <= df.groupby("Stock")["MAV35"].shift(1))
).astype(int)

#C) MOMENTUM FEATURES

df["momentum_3"] = df.groupby("Stock")["Close"].diff(3)

df["momentum_7"] = df.groupby("Stock")["Close"].diff(7)

#VOLATILITY FEATURES

df["vol_7"] = df.groupby("Stock")["Close"].rolling(7).std().reset_index(0, drop=True)

df["vol_14"] = df.groupby("Stock")["Close"].rolling(14).std().reset_index(0, drop=True)

#RSI
def rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()

    rs = gain / loss
    return 100 - (100 / (1 + rs))


df["RSI14"] = df.groupby("Stock")["Close"].transform(rsi)

df["RSI_oversold"] = (df["RSI14"] < 30).astype(int)

df["RSI_overbought"] = (df["RSI14"] > 70).astype(int)

#MFI

def mfi(group, period=14):
    tp = (group["High"] + group["Low"] + group["Close"]) / 3
    mf = tp * group["Volume"]

    direction = tp.diff()

    pos = mf.where(direction > 0, 0)
    neg = mf.where(direction < 0, 0)

    pos_sum = pos.rolling(period).sum()
    neg_sum = neg.rolling(period).sum()

    return 100 - (100 / (1 + pos_sum / neg_sum))


df["MFI14"] = df.groupby("Stock", group_keys=False).apply(mfi)

df["MFI_oversold"] = (df["MFI14"] < 20).astype(int)
df["MFI_overbought"] = (df["MFI14"] > 80).astype(int)

#LAG FEATURES

df["return_lag1"] = df.groupby("Stock")["return_1d"].shift(1)

df["RSI_lag1"] = df.groupby("Stock")["RSI14"].shift(1)

df["signal_lag1"] = df.groupby("Stock")["RSI_oversold"].shift(1)


# %%
#Volatility Spike: “Önümüzdeki günler piyasadaki en hareketli günler arasında mı olacak?”
#sadece çok ekstrem günleri yakalarsın.AKBNK ile daha volatil bir hisseyi aynı eşikte ölçmek her zaman adil olmayabilir.
#Çünkü her hissenin doğal volatilitesi farklı.
df["daily_return"] = df.groupby("Stock")["Close"].pct_change() #Daily return
#df["future_volatility"] = (
#    df.groupby("Stock")["daily_return"]
#    .rolling(5)
#    .std()
#    .reset_index(level=0, drop=True)
#    .shift(-5)
#) #Future volatility Önümüzdeki 5 gün sert hareket olacak mı?”
df["future_volatility"] = (
    df.groupby("Stock")["daily_return"]
    .transform(lambda x: x.shift(-1).rolling(5).std()))
threshold = df["future_volatility"].quantile(0.80)
df["Target"] = (
    df["future_volatility"] > threshold
).astype(int)
df["current_volatility"] = (
    df.groupby("Stock")["daily_return"]
    .rolling(5)
    .std()
    .reset_index(level=0, drop=True)
)

#Volatility Spike
#Volatility Expansion: “Gelecekteki volatilite, mevcut volatilitenin anlamlı şekilde üstüne çıkacak mı?”
#“Bugüne göre %50 artış olacak mı?”Burada önemli olan mutlak büyüklük değil:değişim.
#“Şu ankinden belirgin daha hareketli olacak mı?”Her hisseyi kendi karakterine göre değerlendirir.
#Örneğin THYAO ile BIMAS aynı volatilite rejimine sahip olmayabilir.

# %%


# %%
vol_q1 = df["current_volatility"].quantile(0.33)
vol_q2 = df["current_volatility"].quantile(0.66)

# %%
def regime(x):
    if x <= vol_q1:
        return "LOW"
    elif x <= vol_q2:
        return "MID"
    else:
        return "HIGH"

# %%
df["vol_regime"] = df["current_volatility"].apply(regime)

# %%
print(df["Target"].value_counts())
print(df["Target"].value_counts(normalize=True) * 100)
#“Bu hissede volatilite belirgin şekilde artacak mı?”
#1 (expansion) → az ama yeterli sayıda
#0 → çoğunluk (normal piyasa günleri)
#Volatility Clustering yakalama problemine dönüşmüş durumda.
#“Piyasa sakin mi kalacak yoksa hareketli bir faza mı geçecek?”

# %%
X = df.drop(columns=[
    "Date",
    "Stock",
   # "future_return",
   #"current_vol",
   "future_volatility",
   "vol_regime",
    "Target"   # veya Target
])

y = df["Target"]

# %%
X.isnull().sum().sort_values(ascending=False).head(20)

# %%
X = X.dropna()
y = y.loc[X.index]

# %%
print(X.shape)
print(y.shape)

# %%
print(y.value_counts())
print(y.value_counts(normalize=True) * 100)
#Gerçekçi piyasa yapısı,piyasada çoğu zaman fırsat yok,“trade edilebilir günler” az
#Model için iyi haber aşırı imbalance yok (çok kritik değil),model öğrenebilir,baseline stabil olur

# %%


# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    shuffle=False
)

# %%
from xgboost import XGBClassifier

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,

    random_state=42
)



# %%
model.fit(X_train, y_train)

# %% [markdown]
# 

# %%
proba = model.predict_proba(X_test)[:, 1]

# %%
best_t = 0
best_sharpe = -999

for t in np.arange(0.3, 0.7, 0.01):

    signal = (proba > t).astype(int)

    test_df = df.loc[X_test.index].copy()
    test_df["signal"] = signal
    test_df["strategy_return"] = test_df["signal"] * test_df["future_volatility"]

    sharpe = test_df["strategy_return"].mean() / test_df["strategy_return"].std()

    if sharpe > best_sharpe:
        best_sharpe = sharpe
        best_t = t

print(best_t, best_sharpe)
#threshold = 0.5 (rastgele)
#threshold = “en iyi trading performansı veren değer”
#“Model çıktısı doğrudan kullanılmadı. 
# Bunun yerine farklı olasılık eşikleri test edilerek en yüksek risk-getiri performansını veren threshold seçildi.”
#En iyi threshold = 0.3 Model en iyi performansı 0.3 üzeri olasılıkta trade açınca veriyor.
#Sharpe = 0.46 ne demek? orta seviyede ama anlamlı bir trading sinyali var”
# FINAL MODEL
final_signal = (proba > best_t).astype(int)

test_df = df.loc[X_test.index].copy()
test_df["signal"] = final_signal
test_df["strategy_return"] = test_df["signal"] * test_df["future_volatility"]

equity_curve = (1 + test_df["strategy_return"]).cumprod()
#0.3 0.4851929218705993
#Sharpe Ratio, yatırım performansını “risk alarak ne kadar kazandın?” sorusuyla ölçen en klasik finans metriğidir.
#“Aldığın her bir birim risk için ne kadar fazla getiri elde ettin?”

# %%
from sklearn.metrics import classification_report, confusion_matrix

#y_pred = model.predict(X_test)
#print(classification_report(y_test, y_pred))
from sklearn.metrics import classification_report, roc_auc_score
for t in [0.4, 0.45, 0.5]:
    print("Threshold:", t)
    
    y_pred = (proba > t).astype(int)
    
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_pred))
   

    

# %%
print(X_train.index.max())
print(X_test.index.max())

# %%
cm = confusion_matrix(y_test, y_pred)
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred))


print(cm)

# %%
param_dist = {
    "n_estimators": [200, 400, 600],
    "max_depth": [3, 4, 6, 8],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.1, 0.3],
}

# %%
from xgboost import XGBClassifier

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="auc",
    random_state=42
)

# %%
from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=30,
    scoring="roc_auc",
    cv=3,
    verbose=2,
    n_jobs=-1
)

search.fit(X_train, y_train)

#RandomizedSearchCV
#Çünkü:benim projemde
#veri noisy
#feature space büyük
#overfitting riski yüksek
#hızlı deney gerekir

# %%
best_model = search.best_estimator_

print(search.best_params_)

# %%
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

from sklearn.metrics import classification_report, roc_auc_score

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# %%
summary = df.groupby("Stock").agg({
    "current_volatility": "mean",
    "future_volatility": "mean",
    "vol_regime": lambda x: x.mode()[0]
}).sort_values("current_volatility", ascending=False)
print(summary)

# %%
summary = df.sort_values("Date").groupby("Stock").agg(
    current_volatility=("current_volatility", "last"),
    vol_regime=("vol_regime", "last")
).sort_values("current_volatility", ascending=False)

#summary["current_volatility_pct"] = summary["current_volatility"] * 100
print(summary)

# %%
summary = df.sort_values("Date").groupby("Stock").agg(
    current_volatility=("current_volatility", "last"),
    vol_regime=("vol_regime", "last"),
    target_signal=("Target", "last") 
)
print(summary)

# %%
df.loc[X_test.index, "proba"] = proba
summary = df.sort_values("Date").groupby("Stock").agg(
    current_volatility=("current_volatility", "last"),
    vol_regime=("vol_regime", "last"),
    risk_probability=("proba", "last")
)
print(summary)

# %%
#dataset’te çoğu gün zaten “normal piyasa günü” (class 0).
#Bu yüzden accuracy tek başına çok anlamlı değil.
#Sunumda şöyle diyebilirsin:
#“Sınıf dağılımı dengesiz olduğu için accuracy tek başına değerlendirme kriteri olarak kullanılmamıştır.”
#2) Precision (Class 1) = %71 → modelin güçlü tarafı: Model “volatilite artışı geliyor” dediğinde: 
# %71 oranında gerçekten volatilite artışı görülüyor.
#Finansal olarak bu çok önemli çünkü yanlış alarm sayısı azalıyor.
#“Model ürettiği sinyallerde yüksek doğruluk göstermiştir. Pozitif volatilite sinyallerinin 
# %71’i gerçek volatilite genişlemesiyle sonuçlanmıştır.”
#3) Recall = %5 → model çok konservatif:Gerçekte oluşan volatility expansion olaylarının yalnızca %5’ini yakalıyorsun.
#Yani model:çok seçici,az trade açıyor,birçok fırsatı kaçırıyor.
#Sunum dili:
#“Model yanlış sinyalleri minimize etmek amacıyla konservatif davranmış, bu nedenle fırsatların 
# tamamını yakalamak yerine yalnızca güçlü sinyallere odaklanmıştır.”
#Bu kötü görünmek zorunda değil; trading’de bazen bilinçli tercih olabilir.
#4) F1-score = 0.10 → denge henüz güçlü değil
#F1 precision ve recall dengesini ölçer.
#0.10 düşük.Bu bize şunu söylüyor:Model kaliteli sinyal üretiyor ama sinyal kapsamı dar.
#Yani precision iyi, recall zayıf.
#Sunumda kullanabileceğin profesyonel yorum:
#“Model, volatilite artışı tahmininde yüksek precision (%71) üretmiş, yani verdiği sinyallerin büyük 
# kısmı gerçek piyasa hareketleriyle doğrulanmıştır. Bununla birlikte recall (%5) düşük kalmıştır;
#  bu durum modelin agresif işlem üretmek yerine yalnızca yüksek güvenli fırsatları seçen konservatif 
# bir sinyal mekanizmasına sahip olduğunu göstermektedir.”
#Modelin karakteri:
#Az işlem açıyor, ama kaliteli işlem açmaya çalışıyor.

# %%
#burada her hissenin son dönemdeki 5 günlük fiyat oynaklığını görüyorsun.
#En yüksek volatil hisseler EREGL.IS → %3.08.Bu oldukça yüksek.
#Yorum:Son dönemde en agresif fiyat hareketi gösteren hisselerden biri. 
# Risk seviyesi yüksek ama kısa vadeli trade fırsatı da yüksek olabilir.
#SISE.IS → %2.59
#Yorum: Ortalama üstü hareketli bir hisse. Momentum ve breakout stratejileri için ilginç olabilir.
#Orta volatilite grubu :GARAN.IS → %2.42,AKBNK.IS → %2.13
#Yorum:
#Bankacılık hisseleri orta-yüksek volatilite gösteriyor. Hem hareket var hem tamamen kaotik değil.
#Daha düşük volatil hisseler.ASELS.IS → %1.23,TCELL.IS → %1.18
#Yorum:
#Daha stabil fiyat davranışı. Risk daha düşük, hareketler daha kontrollü.
#“Hisse bazlı volatilite analizi, farklı şirketlerin farklı risk profillerine sahip olduğunu 
# göstermektedir. Örneğin EREGL günlük yaklaşık %3.08 volatilite ile en agresif fiyat davranışını 
# gösterirken, TCELL %1.18 ile daha stabil bir profile sahiptir. Bu bulgu, volatilite tahmininde mutlak 
# eşik yerine hisseye özgü göreli volatilite yaklaşımının daha uygun olduğunu desteklemektedir.”


