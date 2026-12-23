# TrustDesk

A company policy assistant that cites its sources, says when it doesn't know, and blocks prompt injection.

**Live demo:** add your Streamlit link here

**Evaluation score:** add your score here, for example X/15

## The problem

Employees lose time searching policy documents, and a chatbot that invents an answer is worse than none. TrustDesk answers only from the documents and offers a ticket draft when they don't cover the question.

## How it works

1. **Injection check:** pattern rules, then a small AI model, look for attacks.
2. **Search:** TF-IDF finds the closest policy sections.
3. **Answer:** a larger model answers from those sections only and cites them.
4. **Groundedness check:** a second model call confirms the sources support the answer.
5. **Refusal:** if a check fails, the app says it doesn't know.

## Built with

Python, Streamlit, scikit-learn and open-weight models through the Groq API.

## Run it on your computer

1. `pip install -r requirements.txt`
2. Create `.streamlit/secrets.toml` containing `GROQ_API_KEY = "your-key"`
3. `streamlit run app.py`

## Known limits

- TF-IDF matches wording rather than meaning, so unusual phrasing can miss a section.
- The AI checks reduce mistakes but can't catch every one.
- The evaluation is small: 15 questions, scored on outcome and key facts.
- All policies are fictional. Don't enter personal or confidential information.

## How I would move this to Azure

| Now | On Azure |
|---|---|
| Groq API | Azure OpenAI in Microsoft Foundry |
| TF-IDF | Azure AI Search |
| Custom safety checks | Azure AI Content Safety |
| Streamlit Community Cloud | Azure Container Apps |
