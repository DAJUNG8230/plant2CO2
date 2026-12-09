"""Start the real Flask app and exercise real HTTP/UI in one local process.

No model responses are mocked. With absent checkpoints, analysis must remain
unavailable. The uploaded RGB is an explicitly synthetic UI test fixture.
"""
import json
from pathlib import Path
import sys
import threading
import urllib.request

from PIL import Image
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from web.app import app

output = ROOT/'final_review/10_website_tests'
output.mkdir(parents=True,exist_ok=True)
fixture = output/'SYNTHETIC_UI_FIXTURE.png'
Image.new('RGB',(512,512),(60,130,80)).save(fixture)
server = make_server('127.0.0.1',0,app)
thread = threading.Thread(target=server.serve_forever,daemon=True)
thread.start()
base = f'http://127.0.0.1:{server.server_port}'
tests=[]
try:
    for path in ['/','/training-comparison','/api/status','/api/model-versions','/api/training-stages?model=all']:
        with urllib.request.urlopen(base+path) as response:
            body=response.read()
            tests.append(dict(route=path,status=response.status,bytes=len(body)))
            if path=='/api/status':
                (output/'runtime_status.json').write_bytes(body)
    (output/'http_smoke_tests.json').write_text(json.dumps(tests,indent=2))
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
        page = browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
        errors=[];failed_resources=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('response',lambda response:failed_resources.append(dict(url=response.url,status=response.status)) if response.status>=400 else None)
        page.goto(base+'/#workspace',wait_until='networkidle')
        page.wait_for_function("document.getElementById('focusModelSelect').disabled")
        assert page.locator('#analyze').is_disabled()
        assert page.locator('#fourModelGrid article').count()==0
        page.locator('#coeffPreset').select_option('0.235')
        assert page.locator('#coeff').input_value()=='0.235'
        page.locator('#coeffPreset').select_option('custom')
        assert page.locator('#coeff').is_editable()
        page.locator('#file').set_input_files(str(fixture))
        page.wait_for_function("document.getElementById('uploadLabel').textContent.includes('SYNTHETIC_UI_FIXTURE')")
        assert page.locator('#analyze').is_disabled()
        page.screenshot(path=str(output/'website_workspace.png'),full_page=True)
        page.locator('#reset').click()
        assert page.locator('#file').input_value()==''
        page.goto(base+'/training-comparison',wait_until='networkidle')
        assert page.locator('#runStages').is_disabled()
        assert page.locator('#stageCards article').count()==0
        assert not errors, errors
        page.screenshot(path=str(output/'website_training_comparison.png'),full_page=True)
        browser.close()
    report=dict(http_tests=tests,browser_checks='passed',javascript_page_errors=errors,
                missing_snapshot_assets=failed_resources,
                real_model_inference_executed=False,fixture_is_research_data=False,
                limitation='No real checkpoints or image/GT dataset. Missing project-aerial asset belongs to text-only snapshot, not changed by patch.')
    (output/'browser_tests.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False))
finally:
    server.shutdown()
    thread.join(timeout=5)
