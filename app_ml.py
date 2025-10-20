import streamlit as st
import joblib
import pandas as pd

def run_ml():
    st.subheader('수익 예측')
    st.info('아래 데이터를 넣으시면 수익을 예측합니다.')

    rnd = st.number_input('연구개발비', min_value=0)
    admin = st.number_input('운영비', min_value=0)
    marketing = st.number_input('마케팅비', min_value=0)
    state = st.radio('주선택', ['California', 'Florida', 'New York'])

    if st.button('수입 예측'):
        try:
            pipe = joblib.load('./model/pipe.pkl')
        except Exception as e:
            st.error(f'모델 로드에 실패했습니다: {e}')
            return

        new_data = [{'R&D Spend': rnd,
                     'Administration': admin,
                     'Marketing Spend': marketing,
                     'State': state}]

        df_new = pd.DataFrame(data=new_data)
        try:
            y_pred = pipe.predict(df_new)[0]
        except Exception as e:
            st.error(f'예측 중 오류가 발생했습니다: {e}')
            return

        st.info(f'예상 수익은 {format(round(y_pred), ",")} 달러 입니다.')