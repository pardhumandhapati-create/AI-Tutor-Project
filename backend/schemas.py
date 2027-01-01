from pydantic import BaseModel, Field
from typing import List


class LessonOutput(BaseModel):
    topic: str
    explanation: str
    key_points: List[str]
    examples: list[str]
    summary: str

class ImageExplanationOutput(BaseModel):
    topic: str
    image_overview: str
    component_identification: List[str]
    step_by_step_explanation: List[str]
    practical_example: str
    key_learning_points: list[str]
    summary: str

class VivaEvaluationOutput(BaseModel):
    question: str
    transcript: str
    score: float = Field(ge=0, le=10)
    assessment: str
    strengths: list[str]
    missing_points: list[str]
    improvement_suggestions: list[str]
    ideal_answer: str
    feedback: str

class VivaQuestionOutput(BaseModel):
    subject: str
    topic: str
    student_level: str
    question: str
    expected_learning_points: list[str]

class VideoQuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_answer: str
    explanation: str
    difficulty: str
    
class VideoQuizOutput(BaseModel):
    topic: str
    video_summary: str
    questions: List[VideoQuizQuestion]
    
