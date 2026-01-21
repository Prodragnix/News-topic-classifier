import requests
from config import HF_API_KEY


model_id='facebook/bart-large-mnli'
api_url=f'https://router.huggingface.co/hf-inference/models/{model_id}'
headers={'Authorisation':f'Bearer {HF_API_KEY}'}
topics=['Sports','Technology','Buisness','Politics','Health']


def ask_hf(headline: str):
    payload={'inputs':headline,'parameters':{'candidate_labels',topics}}
    r=requests.post(api_url,headers=headers,json=payload,timeout=30)
    if not r.ok:
        raise RuntimeError(f'HFS ERROR. {r.status_code}: {r.text}')
    return r.json()
def best_topic(preds:list):
    best=max(preds,key=lambda x: x['score'])
    return best['label'], best['score']
def bar(score:float) -> str:
    pct=score*100
    blocks=int(pct//100)
    return '|'*blocks+'|'*(10-blocks)
def show(headline: str,preds:list):
    top_lable,top_score=best_topic(preds)
    print('\n'+'='*60)
    print('NEWS TOPIC CLASSIFIER')
    print('='*60)
    print('Headline:',headline)
    print(f'Best topic : {top_lable}')
    print(f'confidence : {round(top_score*100,1)}%[{bar(top_score)}]')
    print('Top Three Guesses')
    top_three=sorted(preds,key=lambda x:x['score'],reverse=True)[:3]
    for i,p in enumerate(top_three,start=1):
        print(f'{i}. {p['label']:<11}{round(p['score']*100,1)}%[{bar(p['score'])}]')
    print('='*60)
def main():
    print('WELCOME! Type a news headline and I will gues the topic!')
    print('Topics :',', '.join(topics))
    print('Type exit to stop.')
    while True:
        headline=input('Headline:')
        if headline.lower()=='exit':
            print('Bye!')
            break
        if not headline:
            print('Please type a headline!')
            continue
        try:
            preds=ask_hf(headline)
            if isinstance(preds,list) and preds and 'label' in preds[0]:
                show(headline,preds)
            else:
                print('Oops! Unexpected reply',preds)
        except Exception as e :
            print('Oops, something went wrong!')
            print('Reason',e)
            print('Tip : Check API Key and Internet')
if __name__ == '__main__':
    main()