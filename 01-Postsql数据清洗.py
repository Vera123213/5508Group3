import pandas as pd
import requests
from sqlalchemy import create_engine
from concurrent.futures import ThreadPoolExecutor, as_completed

# 数据库配置
DB_URI = "postgresql+psycopg2://db_for_class:Class2026!@47.83.174.139:5432/postgres?sslmode=disable"

#  API配置
LLM_API_URL = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
LLM_API_KEY = "23742a8a-c45f-43ea-8655-6d828e55d276"


# 读取数据
def load_data():
    print("连接数据库...")
    engine = create_engine(DB_URI)
    df = pd.read_sql("SELECT * FROM posts", engine)
    print(f"读取完成：共 {len(df)} 条")
    return df


# 处理 list 字段
def process_list_cols(df):
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
            df[col] = df[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
    return df


# 本地快速预筛
KEYWORDS = ["刷单","投资","杀猪盘","返利","贷款","交友","转账","博彩","内幕","解冻"]

def fast_filter(text):
    text = str(text)
    return any(k in text for k in KEYWORDS)


#  调用豆包
def call_api(text):
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "doubao-seed-2-0-lite-260215",
        "messages": [
            {"role": "system", "content": '''
你是一个诈骗识别助手，如果出现以下词：
刷单, 投资, 杀猪盘, 冒充客服, 贷款诈骗, 网贷, 信用卡提额, 中奖, 返利, 冒充公检法, 退款, 账户异常, 保证金, 解冻, 内幕消息, 导师带单, 博彩, 冒充领导, 冒充亲友
则判断为诈骗

只回答：是诈骗 或 非诈骗
            '''},
            {"role": "user", "content": str(text)}
        ],
        "temperature": 0
    }

    try:
        response = requests.post(LLM_API_URL, headers=headers, json=data, timeout=50)
        result = response.json()

        return result["choices"][0]["message"]["content"]

    except Exception as e:
        print("API错误:", e)
        return ""


# ====================== 单条处理 ======================
def process_row(idx, content, total):
    preview = str(content)[:20].replace("\n", "")

    # 本地预筛（省API）
    if not fast_filter(content):
        return idx, False, preview

    res = call_api(content)

    # 关键：转成布尔值
    is_fraud = "诈骗" in res

    return idx, is_fraud, preview


# 并发处理
def clean_and_filter(df, max_workers=5):
    print("====== 开始清洗 ======")

    df = process_list_cols(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=["content"])

    total = len(df)
    print(f"待识别：{total} 条")

    results = [False] * total

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_row, i, row.content, total): i
            for i, row in enumerate(df.itertuples(index=False), 0)
        }

        for count, future in enumerate(as_completed(futures), 1):
            idx, is_fraud, preview = future.result()
            results[idx] = is_fraud

            print(f"[{count}/{total}] 预览: {preview}... → 诈骗: {is_fraud}")

    df["is_fraud"] = results

    # 只保留诈骗数据
    df_clean = df[df["is_fraud"]].copy()

    # 保存
    df_clean.to_csv("cleaned_fraud_data.csv", index=False, encoding="utf-8-sig")

    print(f"完成！诈骗数据：{len(df_clean)} 条")

    return df_clean


#主程序
if __name__ == "__main__":
    df = load_data()
    clean_and_filter(df, max_workers=5)