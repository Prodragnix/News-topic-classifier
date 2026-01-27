import requests
from config import HF_API_KEY
from colorama import Fore, Style


model_id='facebook/bart-large-mnli'
api_url=f'https://router.huggingface.co/hf-inference/models/{model_id}'
headers={'Authorization':f'Bearer {HF_API_KEY}'}
topics=['Spam','Not Spam']


def ask_hf(headline: str):
    payload={'inputs':headline,'parameters':{'candidate_labels':topics}}
    r=requests.post(api_url,headers=headers,json=payload,timeout=30)
    if not r.ok:
        raise RuntimeError(f'HFS ERROR. {r.status_code}: {r.text}')
    return r.json()
def best_topic(preds:list):
    best=max(preds,key=lambda x: x['score'])
    return best['label'], best['score']
def bar(score: float) -> str:
    blocks = int(score * 10)
    return '|' * blocks + '.' * (10 - blocks)

def show(headline: str,preds:list):
    top_label,top_score=best_topic(preds)
    print('\n'+'='*60)
    print(f'{Fore.BLUE}Spam Email Checker!{Style.RESET_ALL}')
    print('='*60)
    print(f'{Fore.CYAN}Title :{Fore.YELLOW}',headline)
    print(f'{Fore.CYAN}Best Guess : {Fore.YELLOW}{top_label}')
    print(f'{Fore.CYAN}Confidence : {Fore.YELLOW}{round(top_score*100,1)}%[{bar(top_score)}]')
    print(f'{Fore.BLUE}Top Three Guesses')
    print('='*60)
def main():
    print(f'{Fore.MAGENTA}WELCOME! Type a email title and I will guess whether it is spam or okay!!')
    print(f'{Fore.CYAN}Topics :{Style.RESET_ALL}',', '.join(topics))
    print(f'{Fore.CYAN}Type {Fore.YELLOW}exit{Fore.CYAN} to stop.')
    while True:
        headline=input(f'{Fore.BLUE}Title:\n{Fore.YELLOW}USER: {Style.RESET_ALL}')
        if headline.lower()=='exit':
            print(f'{Fore.BLUE}Bye!')
            break
        if not headline:
            print(f'{Fore.RED}Please type a title!')
            continue
        try:
            preds=ask_hf(headline)
            if isinstance(preds,list) and preds and 'label' in preds[0]:
                show(headline,preds)
            else:
                print(f'{Fore.RED}Oops! Unexpected reply',preds)
        except Exception as e :
            print(f'{Fore.RED}Oops, something went wrong!')
            print('Reason',e)
            print(f'{Fore.GREEN}Tip : Check API Key and Internet')
if __name__ == '__main__':
    main()