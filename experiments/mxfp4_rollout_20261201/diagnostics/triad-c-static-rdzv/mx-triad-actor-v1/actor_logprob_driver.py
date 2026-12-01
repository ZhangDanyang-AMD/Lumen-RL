"""Publish bounded status after one private, no-update actor forward."""
import argparse
import json
import os
from pathlib import Path
import traceback


def _write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')


def main(argv=None, *, forward=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','model-path','input','output','private-root','data-root','helper-path'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args(argv)
    public_path=args.output
    args.output=args.private_root/'actor-c.json'
    args.timeout_minutes=20
    result={'schema':'mx-logprob-triad-actor-public-v1','status':'failed',
            'training_started':False,'optimizer_step_applied':False,
            'cleanup':{'actor_forward_returned':False},'performance_qualified':False}
    try:
        if forward is None:
            from actor_logprob_adapter import run_forward
            forward=run_forward
        observed=forward(args)
        if observed.get('status')!='private_actor_forward_complete' or observed.get('optimizer_step_applied') is not False:
            raise RuntimeError('actor forward did not confirm no-update completion')
        for key in ('run_id','response_token_count','model_input_sha256','model_output_sha256','private_result_sha256'):
            if key in observed: result[key]=observed[key]
        result.update(status='complete',cleanup={'actor_forward_returned':True})
    except Exception as error:
        result['error_type']=type(error).__name__
        _write_new(args.private_root/'actor-failure.json',{'error':str(error),'traceback':traceback.format_exc()})
    _write_new(public_path,result)
    print(json.dumps(result,sort_keys=True))
    return 0 if result['status']=='complete' else 1


if __name__=='__main__': raise SystemExit(main())
