import os
import io
import shutil
import streamlit as st
import tempfile
import re

from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.retrievers import ContextualCompressionRetriever, MergerRetriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage
from langchain_cohere import CohereRerank
import base64
from email.mime.text import MIMEText
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# --- 1. 환경 설정 및 API 키 로드 ---
try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    COHERE_API_KEY = st.secrets["COHERE_API_KEY"]
except (FileNotFoundError, KeyError):
    st.error("secrets.toml 파일을 찾을 수 없거나 API 키가 설정되지 않았습니다.")
    st.info("앱을 실행하기 전에 .streamlit/secrets.toml 파일에 GOOGLE_API_KEY와 COHERE_API_KEY를 설정해주세요.")
    st.stop()

# --- 2. 핵심 기능 함수 ---

def process_files_for_section(section_name, uploaded_files):
    """(기존과 동일) 특정 섹션에 대해 업로드된 파일들을 처리하고 벡터 스토어를 생성/업데이트합니다."""
    with st.spinner(f"'{section_name}' 섹션의 문서를 처리 중입니다..."):
        all_chunks = []
        temp_dir = tempfile.mkdtemp()
        try:
            for uploaded_file in uploaded_files:
                temp_file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                loader = PyPDFLoader(temp_file_path)
                documents = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=300)
                chunks = text_splitter.split_documents(documents)

                email_regex = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
                for chunk in chunks:
                    if re.search(email_regex, chunk.page_content):
                        chunk.metadata['contains_email'] = True
                    else:
                        chunk.metadata['contains_email'] = False
                
                all_chunks.extend(chunks)
        finally:
            shutil.rmtree(temp_dir)

        embedding_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=GOOGLE_API_KEY)
        
        vector_store = Chroma.from_documents(documents=all_chunks, embedding=embedding_model)
        
        st.session_state.vector_stores[section_name] = vector_store
        for f in uploaded_files:
            # 중복 추가 방지
            if not any(d.get('filename') == f.name and d.get('section') == section_name for d in st.session_state.processed_files):
                st.session_state.processed_files.append({"section": section_name, "filename": f.name})
        st.success(f"'{section_name}' 섹션에 {len(uploaded_files)}개의 문서 처리를 완료했습니다.")


def get_gmail_service():
    """(기존과 동일) Gmail API 서비스 객체를 생성하고 반환합니다."""
    SCOPES = ['https://www.googleapis.com/auth/gmail.send']
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists('credentials.json'):
                st.error("Gmail API 인증 파일(credentials.json)을 찾을 수 없습니다.")
                st.info("Google Cloud Console에서 '데스크톱 앱' 유형으로 OAuth 2.0 클라이언트 ID를 생성하고 credentials.json 파일을 다운로드하여 프로젝트 루트에 배치하세요.")
                return None
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0) 
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    try:
        service = build('gmail', 'v1', credentials=creds)
        return service
    except HttpError as error:
        st.error(f'Gmail 서비스 생성 중 오류 발생: {error}')
        return None

def send_gmail_message(service, to, subject, body):
    """(기존과 동일) 지정된 수신자에게 이메일을 보냅니다."""
    try:
        message = MIMEText(body)
        message['to'] = to
        message['subject'] = subject
        encoded_message = base64.urlsafe_b64encode(message.as_bytes()).decode()
        create_message = {'raw': encoded_message}
        send_message = (service.users().messages().send(userId="me", body=create_message).execute())
        return f"성공적으로 메일을 보냈습니다. (Message ID: {send_message['id']})"
    except HttpError as error:
        return f"메일 전송 중 오류 발생: {error}"
    except Exception as e:
        return f"알 수 없는 오류 발생: {e}"

def get_rag_chain(filter_dict=None):
    """(기존과 동일) 세션에 저장된 벡터 스토어를 기반으로 RAG 체인을 생성합니다."""
    search_kwargs = {'k': 50}
    if filter_dict:
        search_kwargs['filter'] = filter_dict
        st.info("📧 이메일 검색 필터가 적용되었습니다.")
    retrievers = [vs.as_retriever(search_kwargs=search_kwargs) for vs in st.session_state.vector_stores.values()]
    if not retrievers:
        return None
    merged_retriever = MergerRetriever(retrievers=retrievers)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)
    multiquery_retriever = MultiQueryRetriever.from_llm(retriever=merged_retriever, llm=llm)
    reranker = CohereRerank(model="rerank-multilingual-v3.0", top_n=3, cohere_api_key=COHERE_API_KEY)
    compression_retriever = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=multiquery_retriever)
    contextualize_q_system_prompt = "Given a chat history and the latest user question which might reference context in the chat history, formulate a standalone question which can be understood without the chat history. Do NOT answer the question, just reformulate it if needed and otherwise return it as is."
    contextualize_q_prompt = ChatPromptTemplate.from_messages([("system", contextualize_q_system_prompt), MessagesPlaceholder("chat_history"), ("human", "{input}")])
    history_aware_retriever = create_history_aware_retriever(llm, compression_retriever, contextualize_q_prompt)
    qa_system_prompt = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Keep the answer concise and always answer in Korean.\n\n<context>{context}</context>"""
    qa_prompt = ChatPromptTemplate.from_messages([("system", qa_system_prompt), MessagesPlaceholder("chat_history"), ("human", "{input}")])
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)

# <<< 1. (변경) 선택된 로컬 섹션의 파일만 로드하는 새 함수 >>>
def load_selected_local_section(section_name):
    """'./data' 폴더에서 사용자가 선택한 섹션의 PDF 파일들을 찾아 처리합니다."""
    section_path = os.path.join("data", section_name)
    if not os.path.isdir(section_path):
        st.error(f"'{section_name}' 섹션 폴더를 찾을 수 없습니다.")
        return

    pdf_files_to_process = []
    for filename in os.listdir(section_path):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(section_path, filename)
            with open(file_path, "rb") as f:
                file_bytes = f.read()
            
            # Streamlit의 UploadedFile 객체와 유사하게 만들기 위한 Mock 클래스
            class MockUploadedFile:
                def __init__(self, name, data):
                    self.name = name
                    self._data = data
                def getvalue(self):
                    return self._data
            
            mock_file = MockUploadedFile(filename, file_bytes)
            pdf_files_to_process.append(mock_file)

    if pdf_files_to_process:
        st.write(f"'{section_name}' 섹션의 로컬 문서 {len(pdf_files_to_process)}개를 처리합니다...")
        process_files_for_section(section_name, pdf_files_to_process)
    else:
        st.warning(f"'{section_name}' 섹션에 처리할 PDF 파일이 없습니다.")


# --- 3. Streamlit UI 설정 및 세션 초기화 ---
st.set_page_config(page_title="RAG 챗봇", layout="wide", initial_sidebar_state="expanded")
st.title("Rangchain을 이용한 챗봇")

# 세션 상태 초기화
if "vector_stores" not in st.session_state:
    st.session_state.vector_stores = {}
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# <<< 2. (변경) 앱 시작 시 자동 로딩 함수 호출 제거 >>>
# load_local_pdfs_on_startup()

# --- 사이드바 UI ---
with st.sidebar:
    st.header("추가하고 싶은 파일 업로드")
    existing_sections = list(st.session_state.vector_stores.keys())
    new_section_name = st.text_input("새 파일 이름 입력 (예: 과학, 영어,수학)", key="new_section_input")
    
    section_to_process = st.selectbox(
        "문서를 추가할 파일이름을 선택하세요",
        options=existing_sections + ([new_section_name] if new_section_name and new_section_name not in existing_sections else []),
        help="새로운 파일 이름을 입력하거나 기존 파일을 선택하세요."
    )

    uploaded_files = st.file_uploader(
        f"'{section_to_process}' 섹션에 PDF 파일 업로드",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{section_to_process}",
        disabled=(not section_to_process)
    )

    if st.button("업로드한 파일 처리/추가", disabled=(not section_to_process or not uploaded_files)):
        process_files_for_section(section_to_process, uploaded_files)
        st.rerun()

    st.markdown("---")

    # <<< 3. (변경) 로컬 섹션 문서를 선택적으로 불러오는 UI 추가 >>>
    st.header("2. 로컬 섹션 문서 불러오기")
    data_dir = "data"
    if os.path.exists(data_dir):
        local_sections = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        if local_sections:
            selected_local_section = st.selectbox(
                "불러올 로컬 섹션을 선택하세요",
                options=local_sections
            )
            if st.button(f"'{selected_local_section}' 섹션 문서 불러오기"):
                load_selected_local_section(selected_local_section)
                st.rerun()
        else:
            st.info("'data' 폴더 안에 섹션별 하위 폴더가 없습니다.")
    else:
        st.info("'data' 폴더를 생성하고 섹션별로 PDF를 저장하세요.")


    st.markdown("---")
    st.header("3. 현재 처리된 문서 목록")
    if not st.session_state.processed_files:
        st.info("아직 처리된 문서가 없습니다.")
    else:
        sections_in_state = sorted(list(set(f['section'] for f in st.session_state.processed_files)))
        for section in sections_in_state:
            with st.expander(f"📁 {section}"):
                for f in st.session_state.processed_files:
                    if f['section'] == section:
                        st.markdown(f"- 📄 {f['filename']}")
    
    if st.button("모든 내용 초기화", type="primary"):
        st.session_state.clear()
        # 로컬 DB 폴더 등도 삭제하려면 추가 구현 필요
        st.rerun()

# --- 메인 채팅 화면 (기존 코드와 대부분 동일) ---
if not st.session_state.vector_stores:
    st.info("사이드바에서 처리할 문서를 업로드하거나 로컬 섹션을 불러오세요.")
else:
    # 이메일 작성 폼
    if st.session_state.get('send_email_to'):
        with st.form("email_form"):
            st.write(f"**받는 사람:** {st.session_state.send_email_to}")
            subject = st.text_input("제목", key="email_subject_input")
            body = st.text_area("내용", height=200, key="email_body_input")
            col1, col2, _ = st.columns([1, 1, 5])
            with col1:
                submitted = st.form_submit_button("메일 전송")
            with col2:
                cancelled = st.form_submit_button("취소")
            if submitted:
                with st.spinner("메일을 보내는 중입니다..."):
                    service = get_gmail_service()
                    if service:
                        send_gmail_message(service, st.session_state.send_email_to, subject, body)
                        st.session_state.send_email_to = None
                        st.rerun()
                    else:
                        st.error("메일 서비스를 인증할 수 없어 전송에 실패했습니다.")
            if cancelled:
                st.session_state.send_email_to = None
                st.rerun()

    # 채팅 기록 표시 및 이메일 버튼
    for i, message in enumerate(st.session_state.chat_history):
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(message.content)
            if isinstance(message, AIMessage):
                email_regex = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
                found_emails = list(set(re.findall(email_regex, message.content)))
                if found_emails:
                    for email in found_emails:
                        if st.button(f"'{email}' 주소로 메일 보내기", key=f"email_btn_{i}_{email}"):
                            st.session_state.send_email_to = email
                            st.rerun()

    # 사용자 입력 및 AI 답변 처리
    if user_input := st.chat_input("문서 내용에 대해 질문해보세요..."):
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.chat_message("user").markdown(user_input)
        with st.chat_message("assistant"):
            response_container = st.empty()
            current_filter = None
            if "이메일" in user_input or "메일" in user_input:
                current_filter = {"contains_email": True}
            rag_chain = get_rag_chain(filter_dict=current_filter)
            if rag_chain is None:
                st.error("RAG 체인을 생성할 수 없습니다. 문서를 먼저 처리해주세요.")
                st.stop()
            
            response_stream = rag_chain.stream({"input": user_input, "chat_history": st.session_state.chat_history})
            
            full_response = ""
            sources = []
            for chunk in response_stream:
                if "answer" in chunk and chunk["answer"] is not None:
                    full_response += chunk["answer"]
                    response_container.markdown(full_response + "▌")
                if "context" in chunk:
                    sources = chunk["context"]
            
            response_container.markdown(full_response)
            st.session_state.chat_history.append(AIMessage(content=full_response))
            
            if sources:
                with st.expander("📚 답변 출처 보기"):
                    for i, doc in enumerate(sources):
                        st.markdown(f"> {doc.page_content[:200]}...")
               