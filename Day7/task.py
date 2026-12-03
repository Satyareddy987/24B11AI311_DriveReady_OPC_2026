"""Fresh Mart AI Day 7: checkpointed human approval and order recording."""
import csv
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

MODEL_ID = os.getenv('FRESHMART_MODEL', 'openai/gpt-oss-20b')
INVENTORY_FILE = Path(__file__).resolve().parent / 'inventory_template.csv'
HEADERS = ['product_id','product_name','brand','category','unit','price_inr','stock_quantity','location','status','last_verified_at']
api_key = os.getenv('GROQ_API_KEY')
if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get('GROQ_API_KEY')
    except Exception:
        raise EnvironmentError('Set GROQ_API_KEY in Colab Secrets or the environment.') from None
if not api_key:
    raise EnvironmentError('GROQ_API_KEY is missing.')
os.environ['GROQ_API_KEY'] = api_key
llm = ChatGroq(model=MODEL_ID, temperature=0.1, max_retries=3)

class FreshMartState(TypedDict, total=False):
    message: str
    intent: str
    reply: str
    sources: list[str]
    matches: list[dict]
    order: dict
    approved: bool

class IntentResult(BaseModel):
    intent: Literal['inventory','faq','other','order'] = Field(description='order: explicit purchase request; inventory: current product stock or matching products; faq: supermarket policies, returns, food quality or safety; other: greetings and general shopping questions.')

class InventoryFilters(BaseModel):
    product: str = Field(default='', description='Product name or keyword; omit if not requested.')
    category: str = ''
    brand: str = ''
    location: str = ''
    max_price_inr: float | None = Field(default=None, ge=0, description='Maximum price per listed unit in INR, including plain numbers after under or below.')

classifier = llm.with_structured_output(IntentResult)
filter_extractor = llm.with_structured_output(InventoryFilters)

def classify_node(state: FreshMartState) -> FreshMartState:
    try:
        result = classifier.invoke('Classify the request: order for explicit purchase requests; inventory for current store stock or matching products; faq for store policy, returns, quality or allergens; other for greetings, general shopping advice and market prices not tied to stock. Return only the structured intent.\nMessage: ' + state['message'])
        return {'intent': result.intent}
    except Exception:
        return {'intent':'other','reply':'Could not classify the request reliably. Check model access and try again.'}

def route_by_intent(state: FreshMartState) -> Literal['inventory','faq','other','order']:
    intent = state.get('intent','other')
    return intent if intent in ('inventory','faq','other','order') else 'other'

def search_rows(rows, filters):
    """Return only matching AVAILABLE rows with valid price and positive stock."""
    matches = []
    for row in rows:
        if row.get('status','').strip().upper() != 'AVAILABLE':
            continue
        try:
            price = Decimal(row['price_inr'])
            stock = Decimal(row['stock_quantity'])
            if not price.is_finite() or not stock.is_finite() or price < 0 or stock <= 0:
                continue
        except (InvalidOperation, KeyError, TypeError):
            continue
        if filters.max_price_inr is not None and price > Decimal(str(filters.max_price_inr)):
            continue
        if any(value.strip().casefold() not in row.get(key,'').casefold() for key,value in [('product_name',filters.product),('category',filters.category),('brand',filters.brand),('location',filters.location)] if value.strip()):
            continue
        matches.append(row)
    return matches

def inventory_node(state: FreshMartState) -> FreshMartState:
    base = {'matches': [], 'sources': [INVENTORY_FILE.name]}
    if not INVENTORY_FILE.exists():
        return {**base,'reply':'Inventory file is missing. Ask staff for the current inventory.'}
    with INVENTORY_FILE.open(encoding='utf-8-sig',newline='') as file:
        reader = csv.DictReader(file)
        if not set(HEADERS).issubset(reader.fieldnames or []):
            return {**base,'reply':'Invalid inventory headers. Use the supplied template.'}
        rows = list(reader)
    if not rows:
        return {**base,'reply':'No matching AVAILABLE products: the inventory file is empty. Ask staff to add current records.'}
    try:
        filters = filter_extractor.invoke('Extract only explicitly requested product, category, brand, location and maximum unit price. Leave unspecified fields empty or null. Do not invent filters. Use singular product keywords where appropriate.\nRequest: '+state['message'])
    except Exception:
        return {**base,'reply':'Could not extract inventory filters. Please rephrase the request.'}
    matches = search_rows(rows, filters)
    if not matches:
        return {**base,'reply':'No matching AVAILABLE products found in the inventory file. Please confirm with store staff.'}
    lines = ['Matching inventory records (up to 5):']
    for row in matches[:5]:
        lines.append(f"{row['product_id']} | {row['product_name']} | {row['brand']} | {row['unit']} | ₹{row['price_inr']} | Stock: {row['stock_quantity']} | {row['location']} | Verified: {row['last_verified_at']}")
    lines.append('Confirm current availability and price with store staff before purchase.')
    return {**base,'matches':matches,'reply':'\n'.join(lines)}

SUPERMARKET_FAQ = [
    'Returns and refunds: eligibility and deadlines depend on approved written store policy; no specific period is provided here.',
    'Food quality: check packaging integrity, expiry or use-by date, and storage instructions before purchase.',
    'Allergens: review the product label and manufacturer information; never guarantee allergen-free status without verification.',
    'Delivery: charges and eligibility must be confirmed with store staff; no approved fee schedule is provided.',
    'Availability: check current authorised inventory records and reconfirm with staff.'
]

def faq_node(state: FreshMartState) -> FreshMartState:
    answer = llm.invoke('You are Fresh Mart AI FAQ specialist. Answer in English only from these reference facts. If missing, say so and ask staff. Never invent policies or guarantees.\n'+'\n'.join(SUPERMARKET_FAQ)+'\nQuestion: '+state['message']).content
    return {'reply':str(answer),'sources':['SUPERMARKET_FAQ in task.py']}

def other_node(state: FreshMartState) -> FreshMartState:
    if state.get('reply'):
        return {'reply':state['reply'],'sources':[]}
    answer = llm.invoke('You are Fresh Mart AI, an English-only supermarket assistant. Handle greetings and general shopping questions. Ask about budget, preferences and household needs when appropriate. Do not invent current prices, stock, discounts or policies; no live services are connected.\nUser: '+state['message']).content
    return {'reply':str(answer),'sources':[]}


from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from uuid import uuid4
from datetime import datetime, timezone

class OrderRequest(BaseModel):
    product: str = ''
    quantity: int = Field(default=0, ge=0)


def order_node(state):
    req = llm.with_structured_output(OrderRequest).invoke('Extract one explicitly requested product name or ID and quantity in selling units. If missing use empty name or zero. Do not guess. Request: '+state['message'])
    if not req.product or not req.quantity:
        return {'order': {}, 'reply':'Specify one product and quantity.'}
    with INVENTORY_FILE.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    matches = [r for r in search_rows(rows, InventoryFilters()) if req.product.casefold() in (r['product_name'].casefold(), r['product_id'].casefold()) and Decimal(r['stock_quantity']) >= req.quantity]
    if len(matches) != 1:
        return {'order': {}, 'reply':'No unique available product with sufficient stock. Ask staff or specify a product ID.'}
    r = matches[0]
    order = {'order_id':str(uuid4()), 'product_id':r['product_id'], 'product':r['product_name'], 'quantity':req.quantity, 'total_inr':str(Decimal(r['price_inr'])*req.quantity)}
    return {'order':order, 'reply':f"Proposed order: {req.quantity} x {r['product_name']} = INR {order['total_inr']}"}


def approval_node(state):
    decision = interrupt({'proposal':state['order'], 'question':'Approve this order? (yes/no)'})
    return {'approved':str(decision).strip().lower() == 'yes'}


def save_node(state):
    if not state['approved']:
        return {'reply':'Order declined. Nothing saved.'}
    order = state['order']
    path = INVENTORY_FILE.with_name('orders.csv')
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline='',encoding='utf-8') as f:
            if any(r['order_id']==order['order_id'] for r in csv.DictReader(f)):
                return {'reply':'Order already recorded.'}
    with path.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(order)+['status','created_at'])
        if not exists: writer.writeheader()
        writer.writerow({**order,'status':'APPROVED','created_at':datetime.now(timezone.utc).isoformat()})
    return {'reply':'Approved order recorded: '+order['order_id']+'. Staff must confirm fulfilment; stock is not reserved.'}

builder = StateGraph(FreshMartState)
builder.add_node('classify',classify_node)
for name,fn in [('inventory_agent',inventory_node),('faq_agent',faq_node),('general_agent',other_node),('order_agent',order_node),('approval',approval_node),('operations',save_node)]:
    builder.add_node(name,fn)
builder.add_edge(START,'classify')
builder.add_conditional_edges('classify',route_by_intent,{'inventory':'inventory_agent','faq':'faq_agent','other':'general_agent','order':'order_agent'})
for name in ('inventory_agent','faq_agent','general_agent','operations'): builder.add_edge(name,END)
builder.add_conditional_edges('order_agent',lambda s:'approval' if s.get('order') else 'end',{'approval':'approval','end':END})
builder.add_edge('approval','operations')
freshmart_graph=builder.compile(checkpointer=InMemorySaver())

def chat(message, thread_id=None):
    config={'configurable':{'thread_id':thread_id or str(uuid4())}}
    result=freshmart_graph.invoke({'message':message,'reply':'','order':{},'approved':False,'sources':[],'matches':[]},config)
    return result,config

def run_chat():
    while True:
        message=input('You: ').strip()
        if message.lower() in ('exit','quit'): break
        if not message: continue
        result,config=chat(message)
        if result.get('__interrupt__'):
            print(result['reply'])
            result=freshmart_graph.invoke(Command(resume=input('Staff approval (yes/no): ')),config)
        print(result.get('reply',''))

if __name__ == "__main__":
    run_chat()
