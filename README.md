# StudyPlanner (Capstone Project)

## Problem
Modern classes provide an overwhelming amount of information. Students are often expected to synthesize
lectures, slides, textbooks, and supplemental resources on their own, which can quickly lead to burnout
and ineffective studying. Creating a clear, structured study plan from large volumes of material is
difficult and time-consuming.

## Target Audience
- Students learning from large or unstructured knowledge bases (e.g., exams, certifications, self-study)
- Teachers or instructors who want to organize course material into digestible learning plans

## Solution
StudyPlanner is a software tool that ingests course materials and relevant content, searches for the most
important information, and generates a structured study plan tailored to a user’s constraints
(deadlines, availability, and learning goals). The goal is to reduce cognitive overload and help users
study efficiently and sustainably.

## Project Goals
- Reduce student burnout caused by unstructured studying
- Automatically prioritize and organize learning material
- Provide clear, time-bound study plans with checkpoints
- Maintain transparency by linking study tasks to source material

## Running the App

### Prerequisites

- Python 3.10+
- Node.js 18+
- A `.env` file in the project root with the following keys:

```env
API_KEY=your_google_gemini_api_key
PINE_CONE_API_KEY=your_pinecone_api_key
```

### Install dependencies

**Backend:**

```bash
pip install -r backend/requirements.txt
pip install fastapi uvicorn
```

**Frontend:**

```bash
cd frontend
npm install
```

### Start the app

Open two terminals from the project root.

**Terminal 1 — Backend:**

```bash
uvicorn gpt_manager:app --port 5000 --reload
```

**Terminal 2 — Frontend:**

```bash
cd frontend
npm run dev
```

Then open the URL Vite prints (usually `http://localhost:5173`).

## Project Status
This repository currently contains the initial project skeleton and documentation for the capstone
project. Implementation details and code will be added incrementally.
