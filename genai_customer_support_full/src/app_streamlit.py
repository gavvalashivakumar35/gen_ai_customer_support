import streamlit as st, requests
st.set_page_config(page_title='GenAI Customer Support Assistant')
st.title('GenAI Customer Support Assistant (Demo)')
backend = st.text_input('Backend URL', value='http://localhost:8000/answer')
q = st.text_input('Ask a question:')
if st.button('Ask') and q:
    resp = requests.post(backend, json={'question': q, 'top_k': 3})
    if resp.status_code == 200:
        data = resp.json()
        st.subheader('Answer')
        st.write(data['answer'])
        st.subheader('Retrieved Contexts')
        for c in data['contexts']:
            st.write(c)
    else:
        st.error('Backend error: ' + resp.text)