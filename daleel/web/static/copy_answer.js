(function(btn){
  var card = btn.closest('.fq-card');
  var txt = card ? card.querySelector('.fq-answer-text') : null;
  if(!txt) return;
  navigator.clipboard.writeText(txt.innerText.trim()).then(function(){
    var old = btn.innerText;
    var lang = window._currentLang || 'ar';
    btn.innerText = (lang === 'ar') ? 'تم النسخ!' : 'Copied!';
    setTimeout(function(){ btn.innerText = old; }, 1800);
  });
})(this);
