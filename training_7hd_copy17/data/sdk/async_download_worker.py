"""Private pipe worker entrypoint; never imports the training __main__ module."""
import importlib
import json
import sys


class Commands:
    def get(self):
        line=sys.stdin.readline()
        return json.loads(line) if line else None


class Results:
    def put(self,value):
        sys.stdout.write('BOS_PREFETCH_RESULT '+json.dumps(value)+'\n')
        sys.stdout.flush()


def main():
    module,name=sys.argv[1].split(':',1)
    target=getattr(importlib.import_module(module),name)
    # Let the scheduler start more workers before this one's HTTP GET returns.
    print('BOS_PREFETCH_READY', flush=True)
    target(Commands(),Results())


if __name__=='__main__':main()
