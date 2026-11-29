Build a Google Colab notebook named `club_chatbot.ipynb` implementing a topic-locked LangGraph chatbot with persistent PostgreSQL memory (Supabase) and a Gradio web interface.

### 1. Environment & Setup
- Cell 1: Install required packages quietly:
  `!pip -q install langgraph langchain langchain-openai langgraph-checkpoint-postgres "psycopg[binary]" gradio`
- Cell 2 (Imports, Secrets & Configuration):
  - Load `OPENAI_API_KEY` and `SUPABASE_DB_URL` from `google.colab.userdata` (never hardcode or print secrets). Set `os.environ["OPENAI_API_KEY"]`.
  - Define a single configuration constant at the top: `MODEL_NAME = "openai:gpt-6-luna"` and initialize `llm = init_chat_model(MODEL_NAME)`.
  - Define the 5 clubs in a constant list:
    `CLUBS = ["Astronomy", "Cooking", "Football", "World Geography", "Python Programming"]`

### 2. State, Node & Graph
- Define `State(TypedDict)`:
  - `messages: Annotated[list[AnyMessage], add_messages]`
  - `topic: str` (no reducer, so any new topic value overwrites the previous one).
- Define a single node `chatbot(state: State) -> dict`:
  - Dynamically construct a fresh `SystemMessage` on every call using `state["topic"]` (do NOT store the `SystemMessage` in `state["messages"]`).
  - Prompt instructions for the `SystemMessage`:
    "You are the Curious Minds after-school club assistant. The user is currently in the '{topic}' club. You must ONLY answer questions directly related to {topic}. If the user asks about ANY other topic—including topics discussed earlier in this conversation before switching clubs, or off-topic questions framed with a '{topic}' angle—you must politely refuse, explicitly name that we are currently in the '{topic}' club, and remind them that they can switch to another club using the dropdown menu. Never answer off-topic questions."
  - Invoke the model with `[system_msg] + state["messages"]` and return `{"messages": [reply]}`.
- Build the graph using `StateGraph(State)`:
  - Add node `"chatbot"`.
  - Add edges `START -> "chatbot"` and `"chatbot" -> END`.
- Connect the PostgreSQL checkpointer using this exact pattern:
  ```python
  conn = psycopg.connect(
      userdata.get("SUPABASE_DB_URL"),
      autocommit=True,
      row_factory=dict_row,
      prepare_threshold=0,
  )
  checkpointer = PostgresSaver(conn)
  checkpointer.setup()
  graph = builder.compile(checkpointer=checkpointer)
