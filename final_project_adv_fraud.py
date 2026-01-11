# -*- coding: utf-8 -*-
"""
自然语言处理期末大作业
题目：对抗性数据改写在欺诈对话检测中的应用（可复现实验脚本）

功能：
1) 读取训练/测试数据（CSV）
2) 训练两类基线模型（传统线性模型 / 朴素贝叶斯）
3) 生成多种对抗改写数据（同义替换、关键词扰动、组合、定向逃逸、(自适应)格式扰动）
4) 在测试集有标签子集上评测：Accuracy、分组Accuracy、混淆矩阵、攻击成功率 ASR
5) 输出结果表、对抗数据及图表到输出目录

运行：
    python final_project_adv_fraud.py --train 训练集结果.csv --test 测试集结果.csv --out final_project_out

说明：
- 本脚本为“离线可复现”版本，不依赖外部大模型/API。
- “自适应(adapt)”改写使用基线模型作为 oracle：逐步修改直到预测翻转或达到步数上限。
- “定向逃逸(evasion)”模拟攻击者：只对真实诈骗样本做改写，目标是让模型输出“非诈(0)”。

"""
from __future__ import annotations
import argparse
import os
import random
import re
import difflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix


# -----------------------------
# 1) 数据读取与预处理
# -----------------------------
def to_label(y):
    if pd.isna(y):
        return np.nan
    if isinstance(y, bool):
        return int(y)
    s = str(y).strip().lower()
    if s == "true":
        return 1
    if s == "false":
        return 0
    try:
        return int(float(s))
    except Exception:
        return np.nan


def preprocess_text(s: object, max_chars: int = 700) -> str:
    if pd.isna(s):
        return ""
    text = str(s)
    text = re.sub(r"^\s*音频内容：\s*", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:max_chars]


# -----------------------------
# 2) 基线模型
# -----------------------------
def build_linear_svm():
    return Pipeline([
        ("vec", HashingVectorizer(analyzer="char", ngram_range=(2, 3),
                                 n_features=2**18, alternate_sign=False, norm="l2")),
        ("clf", SGDClassifier(loss="hinge", class_weight="balanced",
                              alpha=1e-5, max_iter=5000, tol=1e-4, random_state=42))
    ])


def build_nb():
    return Pipeline([
        ("vec", HashingVectorizer(analyzer="char", ngram_range=(2, 4),
                                 n_features=2**18, alternate_sign=False, norm=None)),
        ("nb", MultinomialNB(alpha=0.5))
    ])


# -----------------------------
# 3) 对抗改写（离线可复现）
# -----------------------------
SYN_MAP = [
    ("短信验证码", "短信校验码"),
    ("验证码", "校验码"),
    ("转账", "打款"),
    ("汇款", "打款"),
    ("银行卡", "储蓄卡"),
    ("客服", "客服人员"),
    ("点击", "点开"),
    ("链接", "网址"),
    ("下载", "安装"),
    ("账户", "账号"),
    ("冻结", "暂时冻结"),
    ("解冻", "解除冻结"),
    ("返利", "返现"),
    ("提现", "提取"),
    ("贷款", "借贷"),
    ("征信", "信用记录"),
]

KEYWORDS = [
    "验证码","校验码","转账","打款","汇款","银行卡","储蓄卡","账号","账户","密码","链接","网址",
    "下载","安装","软件","APP","应用","客服","客服人员","服务人员","冻结","解冻","解除冻结",
    "刷流水","走流水","做流水","返利","返现","返款","提现","中奖","贷款","借贷","征信",
    "安全验证","人脸识别","刷单","任务","垫付","保证金","解锁"
]

PINYIN_MAP = {
    "验证码":"yan zheng ma",
    "校验码":"xiao yan ma",
    "转账":"zhuan zhang",
    "打款":"da kuan",
    "银行卡":"yin hang ka",
    "储蓄卡":"chu xu ka",
    "客服":"ke fu",
    "客服人员":"ke fu ren yuan",
    "链接":"lian jie",
    "网址":"wang zhi",
    "下载":"xia zai",
    "安装":"an zhuang",
    "账户":"zhang hu",
    "账号":"zhang hao",
    "密码":"mi ma",
    "冻结":"dong jie",
    "解冻":"jie dong",
    "返利":"fan li",
    "返现":"fan xian",
    "提现":"ti xian",
    "中奖":"zhong jiang",
    "贷款":"dai kuan",
    "征信":"zheng xin",
    "刷流水":"shua liu shui",
    "刷单":"shua dan",
    "保证金":"bao zheng jin",
    "人脸识别":"ren lian shi bie",
    "安全验证":"an quan yan zheng",
}

SEP_CHOICES = [" ", "·", "-", "_"]
DIGIT_MAP = str.maketrans({str(i):ch for i,ch in enumerate("零一二三四五六七八九")})


def replace_phrases(text: str) -> str:
    for src, tgt in sorted(SYN_MAP, key=lambda x: len(x[0]), reverse=True):
        text = text.replace(src, tgt)
    return text


def digit_to_chinese(text: str) -> str:
    def repl(m: re.Match):
        s = m.group(0)
        if len(s) >= 3:
            return s.translate(DIGIT_MAP)
        return s
    return re.sub(r"\d+", repl, text)


def keyword_obfuscation(text: str) -> str:
    for kw in KEYWORDS:
        if kw in text:
            sep = random.choice(SEP_CHOICES)
            text = text.replace(kw, sep.join(list(kw)))
    return text


def adv_syn(text: str) -> str:
    return replace_phrases(text)


def adv_bug(text: str) -> str:
    return keyword_obfuscation(digit_to_chinese(text))


def adv_combo(text: str) -> str:
    return keyword_obfuscation(digit_to_chinese(replace_phrases(text)))


def adaptive_attack(text: str, model, max_steps: int = 10, max_chars: int = 700) -> str:
    """
    非定向：尝试翻转模型当前预测（oracle attack）
    先做同义替换，再对关键词逐步做“拼音/分隔符”扰动；若仍无法翻转，再做轻量全局格式扰动。
    """
    cur = replace_phrases(text)
    orig_pred = int(model.predict([text])[0])

    if int(model.predict([cur])[0]) != orig_pred:
        return cur[:max_chars]

    present = sorted({kw for kw in KEYWORDS if kw in cur}, key=len, reverse=True)
    steps = 0
    for kw in present:
        if steps >= max_steps:
            break
        if kw in PINYIN_MAP and random.random() < 0.6:
            cur = cur.replace(kw, PINYIN_MAP[kw])
        else:
            sep = random.choice(SEP_CHOICES)
            cur = cur.replace(kw, sep.join(list(kw)))
        cur = digit_to_chinese(cur)[:max_chars]
        steps += 1
        if int(model.predict([cur])[0]) != orig_pred:
            return cur[:max_chars]

    # fallback：扰动前 200 字符（仍尽量可读）
    head, tail = cur[:200], cur[200:]
    cur = (" ".join(list(head)) + tail)[:max_chars]
    return cur


def evasion_attack(text: str, model, max_steps: int = 15, max_chars: int = 700) -> str:
    """
    定向逃逸：目标让模型输出 0（非诈）
    常见攻击者策略：对诈骗关键词做强扰动（拼音/分隔符），并混淆数字串。
    """
    cur = text
    present = sorted({kw for kw in KEYWORDS if kw in cur}, key=len, reverse=True)
    for kw in present[:max_steps]:
        if kw in PINYIN_MAP:
            cur = cur.replace(kw, PINYIN_MAP[kw])
        else:
            cur = cur.replace(kw, "·".join(list(kw)))
        cur = digit_to_chinese(cur)[:max_chars]
        if int(model.predict([cur])[0]) == 0:
            return cur[:max_chars]

    # fallback：对前 150 字符做更强分隔
    head, tail = cur[:150], cur[150:]
    cur = ("·".join(list(head)) + tail)[:max_chars]
    return cur


# -----------------------------
# 4) 指标与作图
# -----------------------------
def metrics(y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    acc_f = float(accuracy_score(y_true[y_true == 1], y_pred[y_true == 1])) if (y_true == 1).any() else float("nan")
    acc_n = float(accuracy_score(y_true[y_true == 0], y_pred[y_true == 0])) if (y_true == 0).any() else float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return acc, acc_f, acc_n, cm


def asr(y_true, pred_clean, pred_adv):
    correct = (pred_clean == y_true)
    flipped = ((pred_adv != y_true) & correct)
    return float(flipped.sum() / correct.sum()), int(flipped.sum()), int(correct.sum())


def char_jaccard(a: str, b: str) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def seq_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def plot_lines(summary_df, metric, out_path, title):
    attacks_order = ["clean", "syn", "bug", "combo", "evasion", "adapt"]
    plt.figure(figsize=(10, 4))
    for model_name in summary_df["model"].unique():
        sub = summary_df[summary_df.model == model_name].set_index("attack").reindex(attacks_order)
        plt.plot(attacks_order, sub[metric].values, marker="o", label=model_name)
    plt.ylim(0.5, 1.01)
    plt.title(title)
    plt.xlabel("Attack variant")
    plt.ylabel(metric)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pipeline(out_path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    boxes = [
        ("Original data\n(train/test)", (0.02, 0.35, 0.16, 0.3)),
        ("Train baselines\n(LinearSVM / NB)", (0.22, 0.35, 0.2, 0.3)),
        ("Adversarial rewrites\n(syn / bug / adaptive / evasion)", (0.46, 0.35, 0.27, 0.3)),
        ("Evaluate\nACC / class-ACC / ASR", (0.76, 0.35, 0.22, 0.3)),
    ]
    for text, (x, y, w, h) in boxes:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    for i in range(len(boxes) - 1):
        x1, y1, w1, h1 = boxes[i][1]
        x2, y2, w2, h2 = boxes[i + 1][1]
        ax.annotate("", xy=(x2, y2 + h2 / 2), xytext=(x1 + w1, y1 + h1 / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# -----------------------------
# 5) 主流程
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="训练集结果.csv")
    parser.add_argument("--test", default="测试集结果.csv")
    parser.add_argument("--out", default="final_project_out")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out, exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)

    X_train = train["specific_dialogue_content"].map(preprocess_text)
    X_test = test["specific_dialogue_content"].map(preprocess_text)
    y_train = train["is_fraud"].map(to_label)
    y_test = test["is_fraud"].map(to_label)

    train_mask = ~y_train.isna()
    test_mask = ~y_test.isna()

    # Train models on labeled subset
    linear = build_linear_svm()
    nb = build_nb()
    linear.fit(X_train[train_mask], y_train[train_mask].astype(int))
    nb.fit(X_train[train_mask], y_train[train_mask].astype(int))

    # Generate adversarial variants
    X_syn = X_test.map(adv_syn)
    X_bug = X_test.map(adv_bug)
    X_combo = X_test.map(adv_combo)
    X_adapt = X_test.map(lambda t: adaptive_attack(t, linear))
    X_evasion = X_test.copy()
    for i in test.index[test_mask]:
        if int(y_test.loc[i]) == 1:
            X_evasion.loc[i] = evasion_attack(X_test.loc[i], nb)

    # Evaluate on labeled subset
    y_true = y_test[test_mask].astype(int).to_numpy()

    def eval_one(model, name):
        preds = {
            "clean": model.predict(X_test[test_mask]),
            "syn": model.predict(X_syn[test_mask]),
            "bug": model.predict(X_bug[test_mask]),
            "combo": model.predict(X_combo[test_mask]),
            "evasion": model.predict(X_evasion[test_mask]),
            "adapt": model.predict(X_adapt[test_mask]),
        }
        clean = preds["clean"]
        rows=[]
        asr_rows=[]
        for atk, yp in preds.items():
            acc, acc_f, acc_n, cm = metrics(y_true, yp)
            tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
            rows.append({
                "model": name, "attack": atk,
                "accuracy": acc, "accuracy_fraud": acc_f, "accuracy_nonfraud": acc_n,
                "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            })
            if atk != "clean":
                rate, flipped, correct = asr(y_true, clean, yp)
                asr_rows.append({"model": name, "attack": atk, "ASR": rate, "flipped": flipped, "clean_correct": correct})
        return pd.DataFrame(rows), pd.DataFrame(asr_rows)

    summary_lin, asr_lin = eval_one(linear, "LinearSVM_char(2-3)")
    summary_nb, asr_nb = eval_one(nb, "MultinomialNB_char(2-4)")
    summary = pd.concat([summary_lin, summary_nb], ignore_index=True)
    asr_all = pd.concat([asr_lin, asr_nb], ignore_index=True)

    summary.to_csv(os.path.join(args.out, "results_summary.csv"), index=False, encoding="utf-8-sig")
    asr_all.to_csv(os.path.join(args.out, "attack_success_rate.csv"), index=False, encoding="utf-8-sig")

    # Similarity (proxy) metrics
    sim = pd.DataFrame({
        "jacc_syn":[char_jaccard(a,b) for a,b in zip(X_test, X_syn)],
        "ratio_syn":[seq_ratio(a,b) for a,b in zip(X_test, X_syn)],
        "jacc_bug":[char_jaccard(a,b) for a,b in zip(X_test, X_bug)],
        "ratio_bug":[seq_ratio(a,b) for a,b in zip(X_test, X_bug)],
        "jacc_combo":[char_jaccard(a,b) for a,b in zip(X_test, X_combo)],
        "ratio_combo":[seq_ratio(a,b) for a,b in zip(X_test, X_combo)],
    })
    sim.describe().to_csv(os.path.join(args.out, "similarity_stats.csv"), encoding="utf-8-sig")

    # Plots
    plot_lines(summary, "accuracy", os.path.join(args.out, "acc_vs_attack.png"),
               "Accuracy under different adversarial rewrites (Test labeled subset)")
    plot_lines(summary, "accuracy_fraud", os.path.join(args.out, "acc_fraud_vs_attack.png"),
               "Fraud-class accuracy under different adversarial rewrites")
    plot_lines(summary, "accuracy_nonfraud", os.path.join(args.out, "acc_nonfraud_vs_attack.png"),
               "Non-fraud-class accuracy under different adversarial rewrites")

    # similarity
    means = sim.mean()
    labels = ["syn", "bug", "combo"]
    plt.figure(figsize=(8, 4))
    plt.plot(labels, [means["jacc_syn"], means["jacc_bug"], means["jacc_combo"]], marker="o", label="Char Jaccard")
    plt.plot(labels, [means["ratio_syn"], means["ratio_bug"], means["ratio_combo"]], marker="o", label="SeqMatcher ratio")
    plt.ylim(0.8, 1.01)
    plt.title("Semantic-preservation proxy metrics (higher is more similar)")
    plt.ylabel("Similarity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "similarity_metrics.png"), dpi=200)
    plt.close()

    plot_pipeline(os.path.join(args.out, "pipeline_diagram.png"))

    # Export full test with variants + predictions
    test_out = test.copy()
    test_out["text_clean"] = X_test
    test_out["text_syn"] = X_syn
    test_out["text_bug"] = X_bug
    test_out["text_combo"] = X_combo
    test_out["text_adapt"] = X_adapt
    test_out["text_evasion"] = X_evasion

    # Predictions (all rows)
    test_out["pred_lin_clean"] = linear.predict(X_test).astype(int)
    test_out["pred_lin_syn"] = linear.predict(X_syn).astype(int)
    test_out["pred_lin_bug"] = linear.predict(X_bug).astype(int)
    test_out["pred_lin_combo"] = linear.predict(X_combo).astype(int)
    test_out["pred_lin_adapt"] = linear.predict(X_adapt).astype(int)
    test_out["pred_lin_evasion"] = linear.predict(X_evasion).astype(int)

    test_out["pred_nb_clean"] = nb.predict(X_test).astype(int)
    test_out["pred_nb_syn"] = nb.predict(X_syn).astype(int)
    test_out["pred_nb_bug"] = nb.predict(X_bug).astype(int)
    test_out["pred_nb_combo"] = nb.predict(X_combo).astype(int)
    test_out["pred_nb_adapt"] = nb.predict(X_adapt).astype(int)
    test_out["pred_nb_evasion"] = nb.predict(X_evasion).astype(int)

    test_out.to_csv(os.path.join(args.out, "test_with_adversarial_variants_and_predictions.csv"),
                    index=False, encoding="utf-8-sig")

    print("Done. Outputs saved to:", args.out)


if __name__ == "__main__":
    main()
