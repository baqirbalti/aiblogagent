import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Load environment variables from .env file
load_dotenv()

# --- ENVIRONMENT SETUP ---
if not os.environ.get("GOOGLE_API_KEY"):
    print("ERROR: GOOGLE_API_KEY not found in .env file.")
    exit()

# --- LLM CONFIGURATION ---
gemini_llm = LLM(
    model="gemini/gemini-2.5-flash",  # same style as your working code
    temperature=0.7,
    api_key=os.environ.get("GOOGLE_API_KEY")
)

# =====================================================================
# === AGENT DEFINITION (One Blog Writer Agent) ===
# =====================================================================

blog_writer = Agent(
    role="Content Writer",
    goal="Write engaging, clear, and informative blog posts.",
    backstory="""You are a skilled content writer with experience in creating 
    blogs on technology, AI, and related fields. You always structure posts 
    with an introduction, body, and conclusion.""",
    verbose=True,
    allow_delegation=False,
    llm=gemini_llm
)

# =====================================================================
# === TASK DEFINITION (Write Blog Task) ===
# =====================================================================

def create_blog_task(topic: str):
    return Task(
        description=f"""Write a detailed blog post on the topic: {topic}.
        The blog should be engaging, well-structured, and 400–600 words long.
        Include an introduction, main body (with subpoints if needed), and a 
        strong conclusion.""",
        expected_output="A polished blog post (markdown format preferred).",
        agent=blog_writer,
        output_file="blog_post.md"  # save output to file
    )

# =====================================================================
# === CREW DEFINITION AND KICKOFF ===
# =====================================================================

if __name__ == "__main__":
    topic = input("Enter a blog topic: ")
    blog_task = create_blog_task(topic)

    crew = Crew(
        agents=[blog_writer],
        tasks=[blog_task],
        process=Process.sequential,
        verbose=True
    )

    print("🚀 Blog Writer Agent is starting work...")
    result = crew.kickoff()

    print("\n\n########################")
    print("✅ Blog Completed!")
    print("########################\n")
    print("Here is the final blog post:\n")
    print(result)
    print("\nThe blog has also been saved to 'blog_post.md'")
