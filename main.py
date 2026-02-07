from fastapi import FastAPI, File, UploadFile
import uvicorn
import requests

from datetime import datetime
from PIL import Image
from PIL.ExifTags import TAGS
import io

import base64
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

responses = []
datetime_taken = ""
last_image_id = 0

# langgraph agent part

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    image_data: str
    mime_type: str

@tool
def create_food_log(food_name: str, food_description: str, food_category: str, calories: int, protein: int, carbs: int, fat: int, quantity: int, unit: str):
    """
    creates a new row inside the Food Tracker google sheet using the provided variables
    Args:
        food_name: the name of the food
        food_description: description of what the food is, how it looks like, and editional details like ingredients, size, etc.
        food_category: the category of the food, examples: Fruit, Vegetable, Meat, Fish, Diary, etc, but can be outside of this list of categories if needed
        calories: how many kcal is the food estimated to be
        protein,carbs,fat: how many grams is it estimated to be
        quantity: how many "unit" of the food is there
        unit: the unit for the "quantity" of the food, examples: serving, bag, bowl, plate, clove(of onion), slice(bread/pizza/etc.), bunch(grapes), etc, can be outside of this list if needed
    """
    google_script_url = "https://script.google.com/macros/s/AKfycbwht9jYd31icfRL8t6W2IOiAjB9CdqCU9L9_5eMG_w6rJFJ5p15BtAO_dK1Ov4xwUVT/exec"
    params = {"type": "food_analyze"}

    image_id = last_image_id + 1

    payload = {'food_log': [image_id, "", food_name, food_description, food_category, calories, protein, carbs, fat, quantity, unit, datetime_taken]}
    response = requests.post(google_script_url, params=params, json=payload)

    responses.append(response.json())
    print(response.json())
    return response.json()

tools = [create_food_log]

model = ChatOpenAI(model="gpt-4o").bind_tools(tools)

def model_call(state: AgentState) -> AgentState:
    print("model ran")

    google_script_url = "https://script.google.com/macros/s/AKfycbwht9jYd31icfRL8t6W2IOiAjB9CdqCU9L9_5eMG_w6rJFJ5p15BtAO_dK1Ov4xwUVT/exec"
    params = {"type": "food_analyze"}
    response = requests.get(google_script_url, params=params)
    data = response.json()
    food_name = list(set(data["food_name"])) # this to remove duplicates
    food_category = list(set(data["food_category"]))
    unit = list(set(data["unit"]))

    global last_image_id
    last_image_id = data["last_image_id"]

    system_prompt = SystemMessage(
    content=[
            {"type": "text", "text": 
            f"""
            from the provided image, create a food log or many food logs using the create_food_log tool depending on how many "foods" are in the provided image
            from which you will fill its fields with information according to the image
            such as these three fields, which has pre-existing values as follows:
                food_name : {food_name}
                food_category : {food_category}
                unit : {unit}
            for these three fields, you are to use these present values whenever it is logical to do so, otherwise, create new values for them as needed
            """}
    ])
    user_prompt = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "here's the image",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{state['mime_type']};base64,{state['image_data']}"},
            }
        ]
    )
            
    response = model.invoke([system_prompt] + [user_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState):
    print("should_continue ran")
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls: # see if there's any mroe tools to be ran
        return "end"
    else:
        return "continue"
    
graph = StateGraph(AgentState)
graph.add_node("agent", model_call)

tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("agent")

graph.add_conditional_edges(
"agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)
graph.add_edge("tools", "agent")

ai_app = graph.compile()

def get_date_taken(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        
        exif_data = image._getexif()
        
        if not exif_data:
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, tag_id)
            if tag_name == "DateTimeOriginal":
                return value.replace(":", "-", 2) 

    except Exception as e:
        print(f"Metadata error: {e}")

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def print_stream(stream): # just a helper function to print the result n stuff better
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

# web api part

app = FastAPI()

@app.get("/")
def home():
    # for testing n stuff
    return {"status": "Server is up on Tailscale!"}

@app.post("/analyze")
def analyze(file: UploadFile = File(...)):
    contents = file.file.read()

    image_data = base64.b64encode(contents).decode("utf-8")
    mime_type = file.content_type or "image/jpeg"

    global datetime_taken
    datetime_taken = get_date_taken(contents)

    # actual call ai usage
    inputs = {"messages": [("system", "analyze the provided image and log food as seen")], "image_data": image_data, "mime_type": mime_type}
    print_stream(ai_app.stream(inputs, stream_mode="values"))

    # return to phone
    return {
        "text": "Success. The following responses were created",
        "responses": responses
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)