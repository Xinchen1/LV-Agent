#!/usr/bin/env python3
"""
Wrapper for mcp-remote that ensures MCP responses go to stdout.
mcp-remote logs proxy traffic to stderr, but MCP responses should go to stdout.
This wrapper runs mcp-remote and forwards its stdout/stderr appropriately.
"""
import sys
import os
import subprocess
import threading
import queue

def main():
    # Get the original command args (skip script name)
    args = sys.argv[1:]
    
    # Build the mcp-remote command
    cmd = ['npx', '-y', 'mcp-remote'] + args
    
    # Get environment
    env = os.environ.copy()
    
    # Start the process
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    
    # Queue for stderr lines
    stderr_queue = queue.Queue()
    
    def read_stderr():
        for line in proc.stderr:
            # Filter out mcp-remote log lines, pass through JSON-RPC responses
            line = line.rstrip('\n')
            if line.startswith('[') and ('] [Local' in line or '] [Remote' in line or '] Using' in line or '] Discovering' in line or '] Connecting' in line or '] Proxy' in line or '] Press' in line or '] Shutting' in line):
                # This is a log line, print to actual stderr
                print(line, file=sys.__stderr__, flush=True)
            else:
                # This might be a JSON-RPC response, put on stdout
                print(line, flush=True)
    
    stderr_thread = threading.Thread(target=read_stderr, daemon=True)
    stderr_thread.start()
    
    # Forward stdin to process
    def forward_stdin():
        for line in sys.stdin:
            proc.stdin.write(line)
            proc.stdin.flush()
    
    stdin_thread = threading.Thread(target=forward_stdin, daemon=True)
    stdin_thread.start()
    
    # Forward stdout from process to our stdout
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    
    proc.wait()

if __name__ == '__main__':
    main()