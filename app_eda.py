import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

DATA_PATH = './data/50_Startups.csv'

def run_eda():
    st.header('EDA - 탐색적 데이터 분석')
    st.markdown('데이터 로드 후 결측치, 분포, 상태(State)별 차이 등을 시각화합니다.')

    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        st.error(f'데이터를 불러오는 데 실패했습니다: {e}')
        return

    if st.checkbox('데이터프레임 보기'):
        st.dataframe(df)

    st.subheader('결측치 확인')
    missing = df.isnull().sum()
    st.write(missing)

    st.subheader('수치형 변수 분포')
    numeric = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cols = st.multiselect('히스토그램 대상 컬럼 선택', numeric, default=numeric)
    if cols:
        fig, axes = plt.subplots(len(cols), 1, figsize=(6, 3*len(cols)))
        if len(cols) == 1:
            axes = [axes]
        for ax, c in zip(axes, cols):
            sns.histplot(df[c], kde=True, ax=ax)
            ax.set_title(c)
        st.pyplot(fig)

    st.subheader('State(주)별 평균 비교')
    st.write(df.groupby('State').mean())
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    df.groupby('State')['Profit'].mean().plot(kind='bar', ax=ax2)
    ax2.set_ylabel('Average Profit')
    st.pyplot(fig2)

    st.subheader('R&D Spend vs Profit (회귀선 포함)')
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    sns.regplot(data=df, x='R&D Spend', y='Profit', scatter_kws={'s':30}, ax=ax3)
    st.pyplot(fig3)

    st.subheader('박스플롯: Marketing Spend by State')
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x='State', y='Marketing Spend', ax=ax4)
    st.pyplot(fig4)

    st.markdown('---')
    st.markdown('원하시면 추가 분석(상관관계 상세, 이상치 처리, 변환 후 모델 성능 비교 등)을 구현해 드리겠습니다.')


if __name__ == '__main__':
    run_eda()
