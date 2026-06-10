"""
智能家庭能源调度优化 - Streamlit 前端展示页
运行方式：streamlit run 智能家庭能源调度前端_app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

T = 24

DEFAULT_APPLIANCES = pd.DataFrame(
    [
        {"电器": "洗衣机", "功率(kW)": 2.0, "运行时长(h)": 2, "期望开始": 9, "期望结束": 12},
        {"电器": "洗碗机", "功率(kW)": 1.5, "运行时长(h)": 2, "期望开始": 18, "期望结束": 21},
        {"电器": "电动车", "功率(kW)": 3.5, "运行时长(h)": 4, "期望开始": 22, "期望结束": 26},
        {"电器": "热水器", "功率(kW)": 2.0, "运行时长(h)": 1, "期望开始": 7, "期望结束": 9},
        {"电器": "空调", "功率(kW)": 1.2, "运行时长(h)": 8, "期望开始": 12, "期望结束": 20},
    ]
)


def hour_text(hour: int) -> str:
    """把 0~26 这样的小时数显示成 00:00~02:00。"""
    return f"{hour % 24:02d}:00"


def build_price(uploaded_file):
    """根据数据集中的 Appliances 字段生成动态分时电价。"""
    if uploaded_file is None:
        # 没上传数据集时，使用一组默认峰谷电价，方便课堂 Demo。
        price = np.ones(24) * 0.6
        price[[8, 9, 10, 18, 19, 20]] = 1.0
        price[[0, 1, 2, 3, 4, 5, 6, 23]] = 0.3
        return price, "未上传数据集，当前使用默认分时电价。"

    data = pd.read_csv(uploaded_file)
    if "date" not in data.columns or "Appliances" not in data.columns:
        st.error("CSV 必须包含 date 和 Appliances 两列。")
        st.stop()

    data["date"] = pd.to_datetime(data["date"])
    data = data.set_index("date")
    hourly_avg = data.groupby(data.index.hour)["Appliances"].mean()

    peak_hours = hourly_avg.sort_values(ascending=False).head(6).index.tolist()
    valley_hours = hourly_avg.sort_values().head(8).index.tolist()

    price = np.ones(24) * 0.6
    price[peak_hours] = 1.0
    price[valley_hours] = 0.3
    return price, "已根据上传数据集生成动态分时电价。"


def normalize_appliances(df: pd.DataFrame):
    """把前端表格转换成算法使用的数据结构。"""
    apps = []
    for _, row in df.iterrows():
        name = str(row["电器"]).strip()
        if not name:
            continue
        power = float(row["功率(kW)"])
        duration = int(row["运行时长(h)"])
        ws = int(row["期望开始"])
        we = int(row["期望结束"])

        if duration <= 0 or power <= 0:
            st.error(f"{name} 的功率和运行时长必须大于 0。")
            st.stop()
        if not (0 <= ws <= 23 and 1 <= we <= 48 and we > ws):
            st.error(f"{name} 的时间窗设置不合法。期望开始建议为 0~23，期望结束要大于开始时间；跨天可填 26。")
            st.stop()

        max_start = we - duration
        if max_start < ws:
            max_start = ws
        apps.append(
            {
                "name": name,
                "power": power,
                "duration": duration,
                "window": [ws, we],
                "start_low": ws,
                "start_high": max_start,
            }
        )

    if not apps:
        st.error("至少需要保留 1 个电器。")
        st.stop()
    return apps


def decode(chromosome, apps):
    """把染色体解码为 24 小时功率矩阵。跨天运行按 24 小时取模显示。"""
    schedule = np.zeros((T, len(apps)))
    for i, app in enumerate(apps):
        start = chromosome[i]
        for k in range(app["duration"]):
            t = (start + k) % 24
            schedule[t, i] += app["power"]
    return schedule


def fitness(chromosome, apps, price, pmax):
    schedule = decode(chromosome, apps)
    total_power = schedule.sum(axis=1)

    cost = float(np.sum(total_power * price))
    over_power = np.maximum(0, total_power - pmax)
    penalty_power = float(np.sum(over_power) * 10)

    dissatisfaction = 0.0
    for start, app in zip(chromosome, apps):
        ws, we = app["window"]
        center = (ws + (we - app["duration"])) / 2.0
        dissatisfaction += abs(start - center)

    return cost + 0.5 * dissatisfaction + penalty_power


def create_population(apps, pop_size):
    population = []
    for _ in range(pop_size):
        chromosome = [np.random.randint(app["start_low"], app["start_high"] + 1) for app in apps]
        population.append(chromosome)
    return population


def mutate(chromosome, apps, mutation_rate):
    new = chromosome.copy()
    for i, app in enumerate(apps):
        if np.random.rand() < mutation_rate:
            new[i] = np.random.randint(app["start_low"], app["start_high"] + 1)
    return new


def genetic_algorithm(apps, price, pmax, pop_size, generations, mutation_rate, elite_size, seed):
    np.random.seed(seed)
    population = create_population(apps, pop_size)
    best_history = []
    best_individual = None
    best_value = float("inf")

    for _ in range(generations):
        fitness_vals = np.array([fitness(ind, apps, price, pmax) for ind in population])
        current_best = float(fitness_vals.min())
        best_history.append(current_best)

        if current_best < best_value:
            best_value = current_best
            best_individual = population[int(fitness_vals.argmin())].copy()

        elite_idx = fitness_vals.argsort()[:elite_size]
        new_population = [population[i] for i in elite_idx]

        probs = 1 / (fitness_vals + 1e-6)
        probs = probs / probs.sum()

        while len(new_population) < pop_size:
            i1, i2 = np.random.choice(len(population), size=2, p=probs)
            p1, p2 = population[i1], population[i2]

            if len(apps) > 1 and np.random.rand() < 0.8:
                pos = np.random.randint(1, len(apps))
                c1 = p1[:pos] + p2[pos:]
                c2 = p2[:pos] + p1[pos:]
            else:
                c1, c2 = p1.copy(), p2.copy()

            new_population.append(mutate(c1, apps, mutation_rate))
            if len(new_population) < pop_size:
                new_population.append(mutate(c2, apps, mutation_rate))

        population = new_population

    best_schedule = decode(best_individual, apps)
    total_power = best_schedule.sum(axis=1)
    final_cost = float(np.sum(total_power * price))
    return best_individual, best_schedule, total_power, best_history, best_value, final_cost


def result_table(best_start, apps, total_power, pmax):
    rows = []
    for app, start in zip(apps, best_start):
        end = start + app["duration"]
        rows.append(
            {
                "电器": app["name"],
                "功率(kW)": app["power"],
                "运行时长(h)": app["duration"],
                "期望时间窗": f"{hour_text(app['window'][0])}-{hour_text(app['window'][1])}",
                "推荐运行时段": f"{hour_text(start)}-{hour_text(end)}",
                "推荐启动时间": hour_text(start),
            }
        )
    return pd.DataFrame(rows), total_power.max() <= pmax


def plot_power_price(total_power, price, pmax):
    hours = np.arange(24)
    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    ax1.bar(hours, total_power, alpha=0.75, label="优化后总功率(kW)")
    ax1.axhline(y=pmax, linestyle="--", label=f"功率上限 {pmax:.1f} kW")
    ax1.set_xlabel("时间 / 小时")
    ax1.set_ylabel("功率(kW)")
    ax1.set_xticks(hours)
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(hours, price, marker="o", linewidth=2, label="动态电价(元/kWh)")
    ax2.set_ylabel("电价(元/kWh)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    return fig


def plot_history(history):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(history, linewidth=2)
    ax.set_xlabel("迭代代数")
    ax.set_ylabel("当前最优适应度")
    ax.set_title("遗传算法收敛曲线")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="智能家庭能源调度优化", page_icon="⚡", layout="wide")

    st.markdown(
        """
        <style>
        .main-title {font-size: 34px; font-weight: 800; margin-bottom: 4px;}
        .sub-title {font-size: 16px; color: #666; margin-bottom: 20px;}
        .metric-card {padding: 14px; border-radius: 12px; background: #f7f7f9; border: 1px solid #eeeeee;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="main-title">智能家庭能源调度优化系统</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">基于动态分时电价与遗传算法，自动生成家庭电器最优启动时间方案。</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("参数设置")
        uploaded_file = st.file_uploader("上传 energydata_complete.csv", type=["csv"])
        pmax = st.number_input("家庭最大功率限制(kW)", min_value=1.0, max_value=20.0, value=5.0, step=0.5)
        pop_size = st.number_input("种群规模", min_value=10, max_value=500, value=50, step=10)
        generations = st.number_input("迭代代数", min_value=10, max_value=1000, value=100, step=10)
        mutation_rate = st.slider("变异概率", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
        elite_size = st.number_input("精英保留数量", min_value=1, max_value=int(pop_size), value=5, step=1)
        seed = st.number_input("随机种子", min_value=0, max_value=9999, value=42, step=1)

    price, price_msg = build_price(uploaded_file)
    st.info(price_msg)

    st.subheader("1. 电器参数")
    st.caption("跨天时间窗可以把结束时间写成 24 以上，例如电动车 22:00-02:00 可写为 22 到 26。")
    edited_df = st.data_editor(
        DEFAULT_APPLIANCES,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "功率(kW)": st.column_config.NumberColumn(min_value=0.1, step=0.1),
            "运行时长(h)": st.column_config.NumberColumn(min_value=1, step=1),
            "期望开始": st.column_config.NumberColumn(min_value=0, max_value=23, step=1),
            "期望结束": st.column_config.NumberColumn(min_value=1, max_value=48, step=1),
        },
    )

    st.subheader("2. 动态分时电价")
    price_df = pd.DataFrame({"小时": [f"{h:02d}:00" for h in range(24)], "电价(元/kWh)": price})
    st.bar_chart(price_df.set_index("小时"))

    run = st.button("开始优化", type="primary", use_container_width=True)

    if run:
        apps = normalize_appliances(edited_df)
        best_start, _, total_power, history, best_value, final_cost = genetic_algorithm(
            apps=apps,
            price=price,
            pmax=pmax,
            pop_size=int(pop_size),
            generations=int(generations),
            mutation_rate=float(mutation_rate),
            elite_size=int(elite_size),
            seed=int(seed),
        )
        table, constraint_ok = result_table(best_start, apps, total_power, pmax)

        st.subheader("3. 优化结果")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("预计日总电费", f"{final_cost:.2f} 元")
        c2.metric("最优适应度", f"{best_value:.2f}")
        c3.metric("最大功率", f"{total_power.max():.2f} kW")
        c4.metric("功率约束", "满足" if constraint_ok else "超限")

        st.dataframe(table, use_container_width=True, hide_index=True)

        st.subheader("4. 图形化展示")
        left, right = st.columns(2)
        with left:
            st.pyplot(plot_power_price(total_power, price, pmax))
        with right:
            st.pyplot(plot_history(history))

        st.subheader("5. 小结")
        if constraint_ok:
            st.success("当前调度方案未超过家庭最大功率限制，且优先将部分负荷安排在低谷电价时段。")
        else:
            st.warning("当前方案存在功率超限，可提高功率上限、调整时间窗，或继续增加迭代次数。")


if __name__ == "__main__":
    main()
