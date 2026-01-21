from flask import Flask, render_template, request, redirect, url_for
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
import os

HF_TOKEN = os.getenv("HF_TOKEN")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    temperature=0.7,
    max_new_tokens=512
)

model = ChatHuggingFace(llm=llm)

app = Flask(__name__)


chat_history = [
    SystemMessage(content="You are a helpful AI assistant")
]

@app.route("/", methods=["GET", "POST"])
def chat():
    global chat_history

    if request.method == "POST":
        user_input = request.form.get("message")

        if user_input:
            chat_history.append(HumanMessage(content=user_input))
            result = model.invoke(chat_history)
            chat_history.append(AIMessage(content=result.content))

        return redirect("/")   # 🔑 PRG pattern

    return render_template("base.html", chat_history=chat_history)

@app.route("/clear", methods=["POST"])
def clear():
    global chat_history
    chat_history = [SystemMessage(content="You are a helpful AI assistant")]
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)
