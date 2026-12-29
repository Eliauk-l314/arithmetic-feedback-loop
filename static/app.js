let currentJob = null;
let selectedFile = null;
const element = (id) => document.getElementById(id);
const stageNames = {
  preparing:'准备数据',training_yolo:'训练检测模型',training_ocr:'训练文字识别模型',evaluating:'评价模型',scoring_candidates:'生成候选预警',training_complete:'三轮训练已完成',feedback_training_complete:'人工反馈训练已完成',failed:'训练需要检查',not_started:'训练尚未启动'
};
const errorNames = {
  correct:'识别正确',missing_region:'遗漏区域',wrong_box:'检测框有误',wrong_text:'文字有误',other:'其他'
};
const stateNames = {
  pending:'待回流',retry:'等待重试',in_label_studio:'待标注复核',confirmed:'已确认正确',evaluation_only:'测试集反馈',reviewed:'已复核'
};
function toast(message) {
  element('toast').textContent = message;
  element('toast').hidden = false;
  setTimeout(() => element('toast').hidden = true, 6000);
}
async function api(url, options = {}) {
  const response = await fetch(url, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || '请求失败');
  return value;
}
function jsonOptions(data) {
  return {
    method:'POST',headers: {
      'Content-Type':'application/json'
    }
    ,body:JSON.stringify(data)
  };
}
function cell(row, value) {
  const item = document.createElement('td');
  item.textContent = value;
  row.appendChild(item);
  return item;
}
async function refresh() {
  try {
    const status = await api('/api/status');
    element('active-side').textContent = status.active_model || '等待首个模型';
    element('active-label').textContent = status.active_model || '首个模型训练中';
    element('training-status').textContent = (stageNames[status.progress.stage] || status.progress.stage) + ' ' + (status.progress.version || '');
    element('recognize').disabled = !selectedFile || !status.active_model || (currentJob && currentJob.status !== 'complete' && currentJob.status !== 'failed');
    element('queue-count').textContent = `待处理反馈 ${status.pending} 条`;
    element('integration-state').textContent = status.label_studio_configured ? '标注平台已配置，错误反馈将进入同步队列。' : '标注平台接通后可同步已有反馈。当前反馈保存在本地队列。';
    element('label-link').href = status.label_studio_url + (status.label_project ? '/projects/' + status.label_project + '/data' : '');
    element('model-table').replaceChildren();
    for (const model of status.models) {
      const row = document.createElement('tr');
      cell(row,model.version);
      cell(row,model.train_pages.length);
      cell(row,model.detector_metrics.test.map50.toFixed(4));
      cell(row,(model.ocr_metrics.test.acc*100).toFixed(2)+'%');
      cell(row,model.detector_metrics.forward_ms.toFixed(2));
      cell(row,model.admitted?'通过':'待检查');
      const action = document.createElement('button');
      action.textContent = model.version === status.active_model ? '使用中' : '启用';
      action.disabled = !model.admitted || model.version === status.active_model;
      action.onclick = async () => {
        try {
          await api('/api/models/activate',jsonOptions( {
            version:model.version
          }));
          toast('模型已切换');
          refresh();
        }
        catch(e) {
          toast(e.message);
        }
      };
      cell(row,'').appendChild(action);
      element('model-table').appendChild(row);
    }
    element('feedback-table').replaceChildren();
    for (const feedback of status.feedback) {
      const row = document.createElement('tr');
      cell(row,'#'+feedback.id);
      cell(row,errorNames[feedback.error_type]||feedback.error_type);
      cell(row,feedback.origin === 'integration_test' ? '系统验收' : '用户反馈');
      cell(row,new Date(feedback.created_at).toLocaleString('zh-CN'));
      cell(row,stateNames[feedback.status]||feedback.status);
      cell(row,feedback.label_task_id||'—');
      element('feedback-table').appendChild(row);
    }
  }
  catch(error) {
    element('training-status').textContent = '连接中断';
  }
}
document.querySelectorAll('nav button').forEach(button => button.onclick = () => {
  document.querySelectorAll('nav button').forEach(item => item.classList.toggle('selected',item === button));
  document.querySelectorAll('.view').forEach(view => view.hidden = view.id !== button.dataset.view);
  refresh();
  const url = new URL(location.href);
  url.searchParams.set('view', button.dataset.view);
  history.replaceState(null, '', url);
});
element('choose-image').onclick = element('empty-choose').onclick = () => element('image-file').click();
element('image-file').onchange = () => {
  selectedFile = element('image-file').files[0];
  if(!selectedFile) return;
  const image = document.createElement('img');
  image.src = URL.createObjectURL(selectedFile);
  image.alt = '待识别图片';
  element('image-area').replaceChildren(image);
  element('image-name').textContent = selectedFile.name;
  element('feedback-form').hidden = true;
  element('results-list').replaceChildren();
  element('result-status').textContent = '图片已添加，点击开始识别';
  currentJob = null;
  refresh();
};
element('recognize').onclick = async () => {
  try {
    element('recognize').disabled = true;
    const form = new FormData();
    form.append('image',selectedFile);
    currentJob = await api('/api/jobs', {
      method:'POST',body:form
    });
    history.replaceState(null, '', '?job=' + currentJob.id);
    element('result-status').textContent = '正在识别，训练期间可能需要等待计算设备';
    pollJob();
  }
  catch(error) {
    toast(error.message);
    refresh();
  }
};
async function pollJob() {
  try {
    currentJob = await api('/api/jobs/'+currentJob.id);
    if(currentJob.status === 'failed') {
      element('result-status').textContent = '本次识别未完成，请查看运行记录';
      refresh();
      return;
    }
    if(currentJob.status !== 'complete') {
      setTimeout(pollJob,2500);
      return;
    }
    const result = currentJob.result;
    const image = document.createElement('img');
    image.src = '/assets/'+currentJob.id+'/annotated.jpg';
    image.alt='检测区域';
    element('image-area').replaceChildren(image);
    element('region-count').textContent = result.detections.length+' 个区域';
    element('result-status').textContent = `模型 ${result.model_version} · 本次请求 ${result.request_seconds.toFixed(1)} 秒`;
    if(currentJob.evaluation_only) element('result-status').textContent += ' · 锁定测试图片，反馈只用于评价';
    element('results-list').replaceChildren();
    result.detections.forEach((item,index) => {
      const row = document.createElement('div');
      row.className='result-row';
      for(const text of [index+1,item.text||'未识别',(item.ocr_confidence*100).toFixed(0)+'%']) {
        const span=document.createElement('span');
        span.textContent=text;
        row.appendChild(span);
      }
      element('results-list').appendChild(row);
    });
    element('feedback-form').hidden=false;
    element('feedback-status').textContent='';
    refresh();
  }
  catch(error) {
    toast(error.message);
  }
}
element('submit-feedback').onclick = async () => {
  try {
    await api('/api/feedback',jsonOptions( {
      job_id:currentJob.id,error_type:element('error-type').value,corrected_text:element('correction').value
    }));
    element('feedback-status').textContent='反馈已保存';
    refresh();
  }
  catch(error) {
    toast(error.message);
  }
};
element('sync-feedback').onclick = async () => {
  try {
    const result=await api('/api/feedback/sync', {
      method:'POST'
    });
    toast(`已同步 ${(result.synced||[]).length} 条`);
    refresh();
  }
  catch(error) {
    toast(error.message);
  }
};
element('rollback').onclick = async () => {
  try {
    await api('/api/models/rollback', {
      method:'POST'
    });
    toast('已回滚');
    refresh();
  }
  catch(error) {
    toast(error.message);
  }
};
refresh();
setInterval(refresh,10000);
const restoredJob = new URLSearchParams(location.search).get('job');
const restoredView = new URLSearchParams(location.search).get('view');
if (['models', 'feedback'].includes(restoredView)) {
  document.querySelector('nav button[data-view="' + restoredView + '"]').click();
}
if (restoredJob && /^[a-f0-9]{32}$/.test(restoredJob)) {
  currentJob = {
    id: restoredJob, status: 'queued'
  };
  element('image-name').textContent = '识别记录 ' + restoredJob.slice(0, 8);
  pollJob();
}
