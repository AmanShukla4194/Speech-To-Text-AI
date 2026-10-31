import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langchain_groq import ChatGroq
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

class ConversationReviewer:
    def __init__(self):
        groq_api_key = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")

        if not GROQ_AVAILABLE:
            self.output_chain = None
            self.status_msg = "Notice: 'langchain-groq' package is not installed."
            return

        if not groq_api_key:
            self.output_chain = None
            self.status_msg = "Notice: 'groq_api_key' or 'GROQ_API_KEY' is not set in environment or secrets."
            return

        try:
            self.llm = ChatGroq(
                temperature=0.5,
                groq_api_key=groq_api_key,
                model_name="llama-3.1-8b-instant"
            )
            self.prompt_template = """
            You are Conversation reviewer. Your Job is to review the conversation based on the review. Generate the Feedback of all unique speakers. MAke sure you indentify the number of speakers if there are only two speakers meaning only two different voices then in feedback you are only supposed to mention the feedbacks of two speakers. If speaker 1 speaks again after speaker 2 then you should mention it speaker 1 not as an extra speaker number.
            The conversation data consists of sentiment as well. So you need to detect the topic of discussion and feedback for each speaker.
            conversation: {conversation}
            """
            self.prompt = PromptTemplate(
                template=self.prompt_template,
                input_variables=["conversation"]
            )
            self.output_chain = self.prompt | self.llm | StrOutputParser()
            self.status_msg = None
        except Exception as e:
            self.output_chain = None
            self.status_msg = f"Error initializing Groq LLM: {str(e)}"

    def review_conversation(self, conversation):
        if not self.output_chain:
            return self.status_msg or "Groq LLM feedback is unavailable."
        try:
            search_output = self.output_chain.invoke({"conversation": conversation})
            return search_output
        except Exception as e:
            return f"Error during conversation review with Groq LLM: {str(e)}"
