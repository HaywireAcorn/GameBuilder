from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.messages import ToolMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from model import model_with_tools, tools_by_name, model_without_thought, artist_model

### DATA TYPES AND STRUCTURE ###
class DataTypes(TypedDict):
    messages: Annotated[list, add_messages]
    agent_requests: dict | None
    is_thinking: bool
    next: str

class AgentRequest(BaseModel):
    from_agent: str
    to_agent: str
    message: str

    request: dict['from_agent', tuple['to_agent', 'message']] = Field(
        ...,
        description='Describes the requests made between agents'
    )

### NODES ###
def main_agent_node(state: dict):
    '''Main LLM call node | Main Agent'''

    return {
        'messages': [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content='''
                        You are a programming agent that builds games using python and pygame.
                        When in need of textures, request them from the artist_agent.
                        Use the tools provided to write and read files onto the Site Directory.
                        Only call tools when prompted to build something,
                        else respond to the user's message and ask what they would like you to do.
                        '''
                    )
                ] + state['messages'],
            )
        ],
        'is_thinking': True,
    }

def artist_agent_node(state: dict):
    '''Artist Agent call node'''

    return {
        'messages': [
            artist_model.invoke(
                [
                    SystemMessage(
                        content='''
                        You are an artist agent that assists in building games.
                        Use the tools provided to generate textures and images.
                        '''
                    )
                ] + state['messages'],
            )
        ]
    }

def make_agent_request(state: dict):
    '''Makes requests between agents'''

    request_llm = model_without_thought.with_structured_output(AgentRequest)

    result = request_llm.invoke(
        [
            SystemMessage(
                content='''
                make a request to a subagent if an agent makes a request else return with str: None
                '''
            )
        ] + state['messages'][-1].content
    )

    return {'agent_requests': result.agent_requests}

def should_call_tool_node(state: dict) -> Literal['tool_node', END]:
    '''Decides Whether to call tools or not'''

    if state['messages'][-1].tool_calls:
        return 'tool_node'
    else:
        return END

def router(state: dict):
    '''Decides whether to call sub_agents or not'''

    if state['agent_requests']:
        return state['agent_requests'].keys()[0]
    else:
        return END

def tool_node(state: dict):
    '''Call Tools'''

    result = []
    for tool_call in state['messages'][-1].tool_calls:
        tool = tools_by_name[tool_call['name']]

        try:
            observation = tool.invoke(tool_call['args'])
        except Exception as e:
            observation = f'Error: {e}'

        result.append(ToolMessage(content=observation, tool_call_id=tool_call['id']))

    return {'messages': result}

def empty_node(state: dict):
    '''Empty Node'''
    return None

def finish_node(state: dict):
    '''Resets Data Types'''
    return {'is_thinking': False, 'agent_requests': None}

### GRAPH BUILDER ###
graph_builder = StateGraph(DataTypes)

graph_builder.add_node('call_llm', main_agent_node)
graph_builder.add_node('tool_node', tool_node)
graph_builder.add_node('finish', finish_node)
graph_builder.add_node('artist', artist_agent_node)
graph_builder.add_node('make_request', make_agent_request)
graph_builder.add_node('empty', empty_node)

graph_builder.add_edge(START, 'call_llm')
graph_builder.add_edge('call_llm', 'make_request')
graph_builder.add_edge('tool_node', 'call_llm')
graph_builder.add_edge('artist', 'call_llm')
graph_builder.add_edge('finish', END)

graph_builder.add_conditional_edges(
    'empty',
    should_call_tool_node,
    {'tool_node': 'tool_node', END: 'finish'}
)

graph_builder.add_conditional_edges(
    'make_request',
    router,
    {'artist_agent': 'artist', END: 'empty'}
)

agent = graph_builder.compile()

if __name__ == '__main__':
    history = []
    while True:
        user_input = HumanMessage(input('Enter a Message: '))

        if user_input in ['exit', 'quit']:
            break

        history.append(user_input)

        print('Thinking...')

        result = agent.invoke({'messages': history}, config={'recursion_limit': 30})
        history = result['messages']

        history[-1].pretty_print()