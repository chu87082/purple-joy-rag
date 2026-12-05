# -*- coding: utf-8 -*-
"""
绘制 RAG 对比实验的分组柱状图。

运行命令（在 D:\\Friendship_Castle 目录下）：
    python plot_results.py

运行成功后会在当前脚本所在目录生成 paper_chart.png。
"""

import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 实验数据（与 PROGRESS.md「实验结果」保持一致，不要随意修改）
# ---------------------------------------------------------------
# 组别名称（x 轴标签）
groups = ["A组", "B组", "全体"]

# 各组「无 RAG」与「有 RAG」的综合得分（0-100）
no_rag_scores = [66.0, 98.0, 82.0]      # 无 RAG
rag_scores = [98.0, 100.0, 99.0]        # 有 RAG

# ---------------------------------------------------------------
# 图表基础配置
# ---------------------------------------------------------------
# 设置中文字体（Windows 自带微软雅黑，避免中文显示为方块）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# 解决负号“-”显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

# 每组柱子的 x 轴坐标（0, 1, 2 对应 A组、B组、全体）
x = range(len(groups))
# 两根柱子在同一组内的位置偏移量，让它们并排显示
bar_width = 0.35

# 无 RAG 柱子位置（偏左）
x_no_rag = [i - bar_width / 2 for i in x]
# 有 RAG 柱子位置（偏右）
x_rag = [i + bar_width / 2 for i in x]

# ---------------------------------------------------------------
# 绘制柱子
# ---------------------------------------------------------------
# 无 RAG：灰色
bars_no_rag = plt.bar(
    x_no_rag,
    no_rag_scores,
    width=bar_width,
    color="#999999",
    label="无 RAG",
)

# 有 RAG：紫色
bars_rag = plt.bar(
    x_rag,
    rag_scores,
    width=bar_width,
    color="#7B2D8E",
    label="有 RAG",
)


# ---------------------------------------------------------------
# 在每根柱子上方添加数值标注
# ---------------------------------------------------------------
def add_value_labels(bars: list) -> None:
    """在柱子上方居中显示对应的数值。"""
    for bar in bars:
        height = bar.get_height()  # 柱子高度，即得分
        # x、y 为文本坐标；va="bottom" 表示文本放在高度值上方
        plt.text(
            bar.get_x() + bar.get_width() / 2,  # 水平居中于柱子
            height + 0.5,                        # 略高于柱子顶端
            f"{height:.1f}",                     # 保留一位小数
            ha="center",
            va="bottom",
            fontsize=10,
        )


add_value_labels(bars_no_rag)
add_value_labels(bars_rag)

# ---------------------------------------------------------------
# 坐标轴与标题
# ---------------------------------------------------------------
# 设置 x 轴刻度位置与组别名称
plt.xticks(list(x), groups)
# y 轴取值范围 0-100，留出上方空间给数值标注
plt.ylim(0, 110)
plt.ylabel("综合得分（0-100）")
plt.title("RAG 对比实验：无 RAG vs 有 RAG 综合得分")

# 图例：显示在右上角
plt.legend(loc="upper left")

# 增加网格线，便于读数（只画 y 方向浅色虚线）
plt.grid(axis="y", linestyle="--", alpha=0.5)

# 去掉多余的上下左右边框，让图表更简洁
plt.tight_layout()

# ---------------------------------------------------------------
# 保存图片
# ---------------------------------------------------------------
# dpi=150 保证打印/论文插图清晰度
plt.savefig("paper_chart.png", dpi=150)
plt.close()  # 释放图形句柄，避免被其他脚本 import 时残留
print("图表已保存：paper_chart.png")