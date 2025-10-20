import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

DATA_PATH = './data/50_Startups.csv'

def run_home():
    st.header('홈 - 데이터 요약')
    st.markdown('이 앱은 `data/50_Startups.csv` 데이터를 사용하여 스타트업 수익을 예측합니다.\n'
                '왼쪽 메뉴에서 EDA 또는 ML을 선택하여 더 자세히 확인하세요.')

    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        st.error(f'데이터를 불러오는 데 실패했습니다: {e}')
        return

    if st.checkbox('원본 데이터 보기'):
        st.dataframe(df)

    st.subheader('기본 통계')
    st.write(df.describe())

    st.subheader('상관관계 히트맵')
    numeric_df = df.select_dtypes(include=['number'])
    if numeric_df.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='Blues', ax=ax)
        st.pyplot(fig)
    else:
        st.warning('상관관계를 계산할 수 있는 수치형 칼럼이 충분하지 않습니다.')

    st.subheader('R&D Spend vs Profit')
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df, x='R&D Spend', y='Profit', hue='State', ax=ax2)
    st.pyplot(fig2)

    st.markdown('### 데이터 다운로드')
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button('CSV 다운로드', data=csv, file_name='50_Startups.csv', mime='text/csv')

    st.markdown('---')
    st.markdown('다음 단계: 사이드바에서 EDA(탐색적 데이터 분석) 또는 ML(모델 실행)을 선택하세요.')


if __name__ == '__main__':
    run_home()
