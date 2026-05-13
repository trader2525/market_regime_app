import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="市場適応型ポートフォリオAI",
    layout="wide"
)

st.title("市場適応型ポートフォリオAI v3 復元版")
st.caption("VIX方向性・疑似GEX相対比較・市場レジーム判定・買い/空売り/現金比率を自動提案")

BENCHMARK = "1306.T"
NIKKEI = "^N225"
VIX = "^VIX"

RISK_WEIGHTS = {
    "ディフェンシブ": {"売買代金": 0.35, "相対リターン": 0.20, "トレンド": 0.35, "高値安値接近": 0.10},
    "中程度": {"売買代金": 0.25, "相対リターン": 0.40, "トレンド": 0.25, "高値安値接近": 0.10},
    "アグレッシブ": {"売買代金": 0.15, "相対リターン": 0.50, "トレンド": 0.20, "高値安値接近": 0.15}
}

ALLOCATION_MAP = {
    "過熱警戒": {"買い": 0.35, "空売り": 0.10, "現金": 0.55},
    "Strong Risk On": {"買い": 0.85, "空売り": 0.00, "現金": 0.15},
    "Risk On": {"買い": 0.70, "空売り": 0.00, "現金": 0.30},
    "Neutral": {"買い": 0.45, "空売り": 0.15, "現金": 0.40},
    "Risk Off": {"買い": 0.20, "空売り": 0.35, "現金": 0.45},
    "Panic": {"買い": 0.05, "空売り": 0.35, "現金": 0.60},
    "恐怖ピークアウト": {"買い": 0.70, "空売り": 0.00, "現金": 0.30},
    "不安定急変警戒": {"買い": 0.15, "空売り": 0.40, "現金": 0.45}
}

st.sidebar.header("入力")

investment_amount = st.sidebar.number_input("運用金額（円）", min_value=10000, max_value=100000000, value=500000, step=10000)
portfolio_size = st.sidebar.slider("買い/空売り 各組入銘柄数", min_value=3, max_value=20, value=5, step=1)
top_liquidity = st.sidebar.slider("売買代金上位何銘柄を分析するか", min_value=50, max_value=1000, value=300, step=50)

risk_type = st.sidebar.radio(
    "リスク許容度",
    ["ディフェンシブ", "中程度", "アグレッシブ"],
    index=1
)

mode_setting = st.sidebar.radio(
    "市場モード",
    ["自動判定", "過熱警戒", "Strong Risk On", "Risk On", "Neutral", "Risk Off", "Panic", "恐怖ピークアウト", "不安定急変警戒"],
    index=0
)

period_map = {
    "短期：1か月": 21,
    "中期：3か月": 63,
    "長期：6か月": 126
}

@st.cache_data(ttl=86400)
def get_jpx_list():
    url = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
    df = pd.read_excel(url)

    df = df.rename(columns={
        "コード": "code",
        "銘柄名": "name",
        "市場・商品区分": "market",
        "33業種区分": "sector"
    })

    df = df[
        df["market"].isin([
            "プライム（内国株式）",
            "スタンダード（内国株式）"
        ])
    ].copy()

    df["ticker"] = df["code"].astype(str) + ".T"
    return df

@st.cache_data(ttl=3600)
def download_data(tickers):
    return yf.download(
        tickers,
        period="9mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True
    )

@st.cache_data(ttl=3600)
def get_single_price_series(ticker):
    try:
        df = yf.download(
            ticker,
            period="9mo",
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if df.empty or "Close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["Close"].dropna()

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        return close

    except Exception:
        return pd.Series(dtype=float)

def get_price_series(data, ticker):
    try:
        close = data[ticker]["Close"].dropna()

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        return close

    except Exception:
        return pd.Series(dtype=float)

def get_volume_series(data, ticker):
    try:
        volume = data[ticker]["Volume"].dropna()

        if isinstance(volume, pd.DataFrame):
            volume = volume.iloc[:, 0]

        return volume

    except Exception:
        return pd.Series(dtype=float)

def percentile_rank(series, value):
    clean = series.dropna()

    if len(clean) == 0:
        return np.nan

    return (clean <= value).mean() * 100

def analyze_gex(vix_series):
    pseudo_gex = -vix_series.copy()

    current = float(pseudo_gex.iloc[-1])
    mean_60 = float(pseudo_gex.tail(60).mean())
    std_60 = float(pseudo_gex.tail(60).std())

    zscore = (current - mean_60) / std_60 if std_60 != 0 else 0
    pct = percentile_rank(pseudo_gex.tail(126), current)

    change_5 = (
        float((pseudo_gex.iloc[-1] - pseudo_gex.iloc[-5]) / abs(pseudo_gex.iloc[-5])) * 100
        if pseudo_gex.iloc[-5] != 0 else 0
    )

    if pct >= 85:
        state = "GEX高位：値動き抑制/楽観過熱寄り"
        point = -2
    elif pct <= 15:
        state = "GEX低位：値動き増幅/不安定寄り"
        point = -2
    elif 40 <= pct <= 60:
        state = "GEX中立圏"
        point = 0
    else:
        state = "GEX通常範囲"
        point = 0

    result = {
        "source": "疑似GEX（-VIX）",
        "current": current,
        "percentile": pct,
        "zscore": zscore,
        "change_5": change_5,
        "state": state,
        "point": point,
        "series": pseudo_gex
    }

    table = pd.DataFrame([
        {"項目": "GEXデータ種別", "値": "疑似GEX（-VIX）"},
        {"項目": "現在値", "値": round(current, 3)},
        {"項目": "過去126日パーセンタイル", "値": f"{pct:.1f}%"},
        {"項目": "60日平均との差 Zスコア", "値": round(zscore, 2)},
        {"項目": "5日変化率", "値": f"{change_5:.2f}%"},
        {"項目": "GEX状態", "値": state}
    ])

    return result, table

def judge_market_mode(data):
    nikkei = get_price_series(data, NIKKEI)
    topix = get_price_series(data, BENCHMARK)
    vix = get_price_series(data, VIX)

    if len(nikkei) < 80:
        nikkei = get_single_price_series(NIKKEI)

    if len(topix) < 80:
        topix = get_single_price_series(BENCHMARK)

    if len(vix) < 30:
        vix = get_single_price_series(VIX)

    if len(nikkei) < 80 or len(topix) < 80 or len(vix) < 30:
        st.error("日経225・TOPIX・VIXのいずれかのデータ取得に失敗しました。時間を置いて再実行してください。")
        st.stop()

    gex_result, gex_table = analyze_gex(vix)

    nikkei_now = float(nikkei.iloc[-1])
    topix_now = float(topix.iloc[-1])
    vix_now = float(vix.iloc[-1])

    nikkei_ma25 = float(nikkei.tail(25).mean())
    nikkei_ma75 = float(nikkei.tail(75).mean())
    topix_ma25 = float(topix.tail(25).mean())
    topix_ma75 = float(topix.tail(75).mean())

    nikkei_25_return = float(nikkei.iloc[-1] / nikkei.iloc[-25] - 1)
    topix_25_return = float(topix.iloc[-1] / topix.iloc[-25] - 1)
    vix_5_change = float(vix.iloc[-1] / vix.iloc[-5] - 1)

    details = []

    def add(item, status, point):
        details.append({
            "判定項目": item,
            "状態": status,
            "点数": point
        })

    score = 0
    overheating = False
    panic_peakout = False
    instability = False

    if vix_now < 14:
        add("VIX水準", "超低位・楽観過熱", -3)
        score -= 3
        overheating = True
    elif vix_now < 16:
        add("VIX水準", "低位・やや楽観", -1)
        score -= 1
    elif vix_now < 20:
        add("VIX水準", "通常圏", 1)
        score += 1
    elif vix_now < 25:
        add("VIX水準", "警戒圏", -1)
        score -= 1
    elif vix_now < 35:
        add("VIX水準", "恐怖圏", -2)
        score -= 2
    else:
        add("VIX水準", "パニック圏", -4)
        score -= 4

    if vix_5_change > 0.20:
        add("VIX 5日変化率", "急騰中", -3)
        score -= 3
        instability = True
    elif vix_5_change > 0.10:
        add("VIX 5日変化率", "上昇警戒", -1)
        score -= 1
    elif vix_5_change < -0.15:
        add("VIX 5日変化率", "低下開始", 2)
        score += 2
    else:
        add("VIX 5日変化率", "大きな急変なし", 0)

    gex_pct = gex_result["percentile"]
    gex_point = gex_result["point"]
    score += gex_point
    add("GEX相対位置", gex_result["state"], gex_point)

    if gex_pct >= 85 and vix_now < 16:
        overheating = True
        add("GEX×VIX複合判定", "低VIXかつGEX高位：過熱警戒", -2)
        score -= 2

    if gex_pct <= 15 and vix_5_change > 0.10:
        instability = True
        add("GEX×VIX複合判定", "GEX低位かつVIX上昇：急変警戒", -2)
        score -= 2

    if gex_pct <= 20 and vix_5_change < -0.10 and nikkei_25_return > -0.03:
        panic_peakout = True
        add("GEX×VIX複合判定", "恐怖圏からの改善：ピークアウト候補", 3)
        score += 3

    if vix_now >= 25 and vix_5_change < -0.10 and nikkei_25_return > -0.03:
        panic_peakout = True
        add("恐怖ピークアウト判定", "VIX高位だが低下開始", 3)
        score += 3
    else:
        add("恐怖ピークアウト判定", "未確認", 0)

    if nikkei_now > nikkei_ma25:
        add("日経225 > 25日線", "OK", 1)
        score += 1
    else:
        add("日経225 > 25日線", "NG", -1)
        score -= 1

    if nikkei_now > nikkei_ma75:
        add("日経225 > 75日線", "OK", 1)
        score += 1
    else:
        add("日経225 > 75日線", "NG", -1)
        score -= 1

    if topix_now > topix_ma25:
        add("TOPIX連動ETF > 25日線", "OK", 1)
        score += 1
    else:
        add("TOPIX連動ETF > 25日線", "NG", -1)
        score -= 1

    if topix_now > topix_ma75:
        add("TOPIX連動ETF > 75日線", "OK", 1)
        score += 1
    else:
        add("TOPIX連動ETF > 75日線", "NG", -1)
        score -= 1

    if nikkei_25_return > 0.05:
        add("日経225 25日リターン", "強い上昇", 2)
        score += 2
    elif nikkei_25_return > 0:
        add("日経225 25日リターン", "上昇", 1)
        score += 1
    elif nikkei_25_return < -0.05:
        add("日経225 25日リターン", "大幅下落", -2)
        score -= 2
    else:
        add("日経225 25日リターン", "弱含み", -1)
        score -= 1

    if topix_25_return > 0.03:
        add("TOPIX 25日リターン", "上昇", 1)
        score += 1
    elif topix_25_return < -0.03:
        add("TOPIX 25日リターン", "下落", -1)
        score -= 1
    else:
        add("TOPIX 25日リターン", "横ばい", 0)

    if panic_peakout:
        mode = "恐怖ピークアウト"
    elif overheating:
        mode = "過熱警戒"
    elif instability:
        mode = "不安定急変警戒"
    elif score >= 7:
        mode = "Strong Risk On"
    elif score >= 4:
        mode = "Risk On"
    elif score >= 1:
        mode = "Neutral"
    elif score >= -4:
        mode = "Risk Off"
    else:
        mode = "Panic"

    details_df = pd.DataFrame(details)
    details_df.loc[len(details_df)] = ["合計スコア", mode, score]

    metrics = {
        "vix_now": vix_now,
        "vix_5_change": vix_5_change * 100,
        "nikkei_25_return": nikkei_25_return * 100,
        "topix_25_return": topix_25_return * 100,
        "score": score,
        "nikkei": nikkei,
        "topix": topix,
        "vix": vix,
        "gex_result": gex_result,
        "gex_table": gex_table
    }

    return mode, details_df, metrics

def calculate_stock_score(data, ticker, benchmark, nikkei, days, name, market, sector):
    price = get_price_series(data, ticker)
    volume = get_volume_series(data, ticker)
    benchmark_price = get_price_series(data, benchmark)
    nikkei_price = get_price_series(data, nikkei)

    if len(price) < days + 30 or len(volume) < days + 30 or len(benchmark_price) < days + 30 or len(nikkei_price) < 55:
        return None

    current_price = float(price.iloc[-1])
    past_price = float(price.iloc[-days])

    if current_price <= 0 or past_price <= 0:
        return None

    stock_return = current_price / past_price - 1
    benchmark_return = benchmark_price.iloc[-1] / benchmark_price.iloc[-days] - 1
    relative_topix = stock_return - benchmark_return

    stock_25_return = price.iloc[-1] / price.iloc[-25] - 1
    nikkei_25_return = nikkei_price.iloc[-1] / nikkei_price.iloc[-25] - 1
    relative_nikkei_25 = stock_25_return - nikkei_25_return

    avg_volume = volume.tail(20).mean()
    trading_value = current_price * avg_volume

    ma20 = price.tail(20).mean()
    ma60 = price.tail(60).mean()

    uptrend_score = 0
    if current_price > ma20:
        uptrend_score += 1
    if ma20 > ma60:
        uptrend_score += 1
    if current_price > price.tail(days).mean():
        uptrend_score += 1

    downtrend_score = 0
    if current_price < ma20:
        downtrend_score += 1
    if ma20 < ma60:
        downtrend_score += 1
    if current_price < price.tail(days).mean():
        downtrend_score += 1

    period_high = price.tail(days).max()
    period_low = price.tail(days).min()

    high_score = current_price / period_high if period_high > 0 else 0
    low_score = period_low / current_price if current_price > 0 else 0

    volatility = price.pct_change().tail(60).std()

    return {
        "ticker": ticker,
        "銘柄名": name,
        "市場": market,
        "業種": sector,
        "現在株価": current_price,
        "期間リターン（%）": stock_return * 100,
        "TOPIXリターン（%）": benchmark_return * 100,
        "対TOPIXアウトパフォーム率（%）": relative_topix * 100,
        "25日リターン（%）": stock_25_return * 100,
        "日経225_25日リターン（%）": nikkei_25_return * 100,
        "25日対日経225アウトパフォーム率（%）": relative_nikkei_25 * 100,
        "20日平均売買代金": trading_value,
        "上昇トレンド点": uptrend_score,
        "下落トレンド点": downtrend_score,
        "高値接近度": high_score,
        "安値接近度": low_score,
        "60日ボラティリティ": volatility
    }

def build_ranking(data, jpx_df, days, risk_type, side):
    rows = []

    for _, row in jpx_df.iterrows():
        result = calculate_stock_score(
            data=data,
            ticker=row["ticker"],
            benchmark=BENCHMARK,
            nikkei=NIKKEI,
            days=days,
            name=row["name"],
            market=row["market"],
            sector=row["sector"]
        )

        if result is not None:
            rows.append(result)

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    df = df.sort_values("20日平均売買代金", ascending=False).head(top_liquidity)

    df["売買代金順位"] = df["20日平均売買代金"].rank(ascending=False)
    df["低ボラ順位"] = df["60日ボラティリティ"].rank(ascending=True)

    w = RISK_WEIGHTS[risk_type]

    if side == "買い":
        df["相対リターン順位"] = df["対TOPIXアウトパフォーム率（%）"].rank(ascending=False)
        df["トレンド順位"] = df["上昇トレンド点"].rank(ascending=False)
        df["高値安値接近順位"] = df["高値接近度"].rank(ascending=False)
    else:
        df["相対リターン順位"] = df["対TOPIXアウトパフォーム率（%）"].rank(ascending=True)
        df["トレンド順位"] = df["下落トレンド点"].rank(ascending=False)
        df["高値安値接近順位"] = df["安値接近度"].rank(ascending=False)

    base_score = (
        (len(df) - df["売買代金順位"] + 1) * w["売買代金"] +
        (len(df) - df["相対リターン順位"] + 1) * w["相対リターン"] +
        (len(df) - df["トレンド順位"] + 1) * w["トレンド"] +
        (len(df) - df["高値安値接近順位"] + 1) * w["高値安値接近"]
    )

    if risk_type == "ディフェンシブ":
        df["総合スコア"] = base_score + (len(df) - df["低ボラ順位"] + 1) * 0.20
    elif risk_type == "アグレッシブ":
        df["総合スコア"] = base_score - (len(df) - df["低ボラ順位"] + 1) * 0.05
    else:
        df["総合スコア"] = base_score

    return df.sort_values("総合スコア", ascending=False)

def build_portfolio(ranking_df, amount_jpy, size, risk_type):
    selected = ranking_df.head(size).copy()

    if selected.empty or amount_jpy <= 0:
        return selected, 0, amount_jpy

    if risk_type == "ディフェンシブ":
        selected["配分ウェイト"] = selected["総合スコア"] / selected["総合スコア"].sum()
        selected["配分ウェイト"] = selected["配分ウェイト"].clip(upper=0.25)
        selected["配分ウェイト"] = selected["配分ウェイト"] / selected["配分ウェイト"].sum()
    elif risk_type == "アグレッシブ":
        selected["配分ウェイト"] = selected["総合スコア"] / selected["総合スコア"].sum()
    else:
        selected["配分ウェイト"] = 1 / len(selected)

    selected["目標投資額"] = amount_jpy * selected["配分ウェイト"]
    selected["株数"] = np.floor(selected["目標投資額"] / selected["現在株価"]).astype(int)
    selected["投資額"] = selected["株数"] * selected["現在株価"]
    selected = selected[selected["株数"] > 0]

    total = selected["投資額"].sum()
    cash = amount_jpy - total

    return selected, total, cash

if st.button("GEX相対比較つきポートフォリオを作成する"):
    with st.spinner("JPX銘柄リスト取得中..."):
        jpx_df = get_jpx_list()

    tickers = jpx_df["ticker"].tolist()
    tickers.extend([BENCHMARK, NIKKEI, VIX])

    with st.spinner("株価・指数・VIXデータ取得中..."):
        data = download_data(tickers)

    auto_mode, mode_df, metrics = judge_market_mode(data)
    market_mode = auto_mode if mode_setting == "自動判定" else mode_setting

    allocation = ALLOCATION_MAP[market_mode]
    buy_amount = investment_amount * allocation["買い"]
    short_amount = investment_amount * allocation["空売り"]
    cash_amount = investment_amount * allocation["現金"]

    st.subheader("市場モード判定")

    st.metric("市場モード", market_mode)
    st.metric("総合スコア", metrics.get("score", np.nan))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VIX", f"{metrics['vix_now']:.2f}")
    c2.metric("VIX 5日変化率", f"{metrics['vix_5_change']:.2f}%")
    c3.metric("日経225 25日リターン", f"{metrics['nikkei_25_return']:.2f}%")
    c4.metric("TOPIX 25日リターン", f"{metrics['topix_25_return']:.2f}%")

    st.subheader("GEX相対比較")
    st.dataframe(metrics["gex_table"], use_container_width=True)

    st.subheader("推奨配分")

    a1, a2, a3 = st.columns(3)
    a1.metric("買い比率", f"{allocation['買い']:.0%}", f"{buy_amount:,.0f} 円")
    a2.metric("空売り比率", f"{allocation['空売り']:.0%}", f"{short_amount:,.0f} 円")
    a3.metric("現金比率", f"{allocation['現金']:.0%}", f"{cash_amount:,.0f} 円")

    st.subheader("判定内訳")
    st.dataframe(mode_df, use_container_width=True)

    with st.expander("市場チャート・GEXチャートを表示"):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=metrics["nikkei"].index, y=metrics["nikkei"], name="日経225"))
        fig.add_trace(go.Scatter(x=metrics["nikkei"].index, y=metrics["nikkei"].rolling(25).mean(), name="25日線"))
        fig.add_trace(go.Scatter(x=metrics["nikkei"].index, y=metrics["nikkei"].rolling(75).mean(), name="75日線"))
        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=metrics["vix"].index, y=metrics["vix"], name="VIX"))
        fig2.add_trace(go.Scatter(x=metrics["vix"].index, y=metrics["vix"].rolling(20).mean(), name="VIX 20日平均"))
        st.plotly_chart(fig2, use_container_width=True)

        gex_series = metrics["gex_result"]["series"]
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=gex_series.index, y=gex_series, name="疑似GEX"))
        fig3.add_trace(go.Scatter(x=gex_series.index, y=gex_series.rolling(20).mean(), name="20日平均"))
        st.plotly_chart(fig3, use_container_width=True)

    tabs = st.tabs(["短期：1か月", "中期：3か月", "長期：6か月"])

    for tab, label in zip(tabs, period_map.keys()):
        with tab:
            days = period_map[label]

            st.subheader(f"{label} 市場適応型ポートフォリオ")

            with st.spinner("買い候補分析中..."):
                buy_ranking = build_ranking(data, jpx_df, days, risk_type, "買い")

            with st.spinner("空売り候補分析中..."):
                short_ranking = build_ranking(data, jpx_df, days, risk_type, "空売り")

            buy_pf, buy_total, buy_cash = build_portfolio(
                buy_ranking,
                buy_amount,
                portfolio_size,
                risk_type
            )

            short_pf, short_total, short_cash = build_portfolio(
                short_ranking,
                short_amount,
                portfolio_size,
                risk_type
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("総運用金額", f"{investment_amount:,.0f} 円")
            m2.metric("買い建玉", f"{buy_total:,.0f} 円")
            m3.metric("空売り建玉", f"{short_total:,.0f} 円")
            m4.metric("現金目安", f"{cash_amount + buy_cash + short_cash:,.0f} 円")

            st.subheader("買い候補ポートフォリオ")
            if buy_pf.empty:
                st.info("買い配分が小さい、または組入可能銘柄がありません。")
            else:
                st.dataframe(buy_pf, use_container_width=True)

            st.subheader("空売り候補ポートフォリオ")
            if short_pf.empty:
                st.info("空売り配分が小さい、または組入可能銘柄がありません。")
            else:
                st.dataframe(short_pf, use_container_width=True)

            combined = []

            if not buy_pf.empty:
                temp = buy_pf.copy()
                temp["区分"] = "買い"
                combined.append(temp)

            if not short_pf.empty:
                temp = short_pf.copy()
                temp["区分"] = "空売り"
                combined.append(temp)

            if combined:
                combined_df = pd.concat(combined)

                st.subheader("構成比")

                fig4 = px.pie(
                    combined_df,
                    names="銘柄名",
                    values="投資額",
                    color="区分",
                    title=f"{label} 構成比"
                )

                st.plotly_chart(fig4, use_container_width=True)

            st.subheader("買い候補ランキング 上位20")
            st.dataframe(buy_ranking.head(20), use_container_width=True)

            st.subheader("空売り候補ランキング 上位20")
            st.dataframe(short_ranking.head(20), use_container_width=True)

else:
    st.info("左側で運用金額・リスク許容度を入力し、ボタンを押してください。")

st.divider()

st.caption(
    "注意：本アプリは市場状態と銘柄条件に基づく機械的スクリーニングであり、投資助言ではありません。疑似GEXはVIXを用いた簡易代替指標です。"
)