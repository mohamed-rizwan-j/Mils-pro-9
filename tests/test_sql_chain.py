import pytest
import json
from sqlalchemy import create_engine, text
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr
from src.sql_chain import SqlChain, check_sql


class RecordingChatModel(BaseChatModel):
    _responses:list=PrivateAttr(default_factory=list)
    _calls:list=PrivateAttr(default_factory=list)

    def __init__(self,responses):
        super().__init__()
        self._responses=list(responses)
        self._calls=[]

    @property
    def _llm_type(self): return "recording-test-model"

    def _generate(self,messages,stop=None,run_manager=None,**kwargs):
        self._calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._responses.pop(0)))])

def test_select_allowed(): check_sql("SELECT SUM(total_amount) FROM orders WHERE status != 'cancelled'")
@pytest.mark.parametrize("query",["DELETE FROM orders","SELECT 1; DROP TABLE orders","PRAGMA table_info(orders)","UPDATE orders SET status='x'"])
def test_write_or_admin_sql_rejected(query):
    with pytest.raises(ValueError): check_sql(query)


def test_sql_chain_uses_langchain_message_history_for_followup_turns():
    engine=create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE facts (value INTEGER NOT NULL)"))
        connection.execute(text("INSERT INTO facts(value) VALUES (7)"))
    model=RecordingChatModel([
        json.dumps({"sql":"SELECT value FROM facts"}),
        json.dumps({"sql":"SELECT value FROM facts"}),
    ])
    chain=SqlChain(llm=model,database_engine=engine)
    chain.ask("What is the value?")
    chain.ask("And what was it again?")

    # The second LangChain model invocation must receive the earlier human turn,
    # the generated SQL response, and the real executed database answer.
    second_prompt="\n".join(message.content for message in model._calls[1])
    assert any(isinstance(message,HumanMessage) and "What is the value?" in message.content
               for message in model._calls[1])
    assert any(isinstance(message,AIMessage) and '"sql": "SELECT value FROM facts"' in message.content
               for message in model._calls[1])
    assert "Database result: [[7]]" in second_prompt
    assert len(chain.memory.messages)>=5
