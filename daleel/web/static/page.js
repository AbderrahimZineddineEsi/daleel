(function() {
    window._activeFeedbackFid = null;
    window._activeFeedbackType = null;
    window._currentLang = 'ar';

    window._i18n = {
      ar: {
        modal_up_title: "تأكيد صحة الإجابة",
        modal_up_desc: "هل هذه الفتوى تجيب مباشرة وبدقة على سؤالك؟ سيتم حفظها كإجابة معتمدة لتدريب نموذج لَيا.",
        modal_down_title: "الإبلاغ عن عدم دقة الإجابة",
        modal_down_desc: "هل هذه الفتوى لا تجيب على سؤالك أو صُنفت بالخطأ؟ سيتم حفظ تقريرك لتحسين وتدريب نموذج لَيا.",
        modal_comment_placeholder: "ملاحظة أو توضيح إضافي (اختياري)...",
        modal_submit: "إرسال التقييم",
        modal_cancel: "إلغاء",
        toast_success: "جزاكم الله خيراً، تم تسجيل تقييمك لتدريب لَيا.",
      },
      en: {
        modal_up_title: "Confirm Direct Answer",
        modal_up_desc: "Does this fatwa directly and accurately answer your question? It will be saved as a verified answer to train Laya.",
        modal_down_title: "Report Inaccuracy",
        modal_down_desc: "Does this fatwa fail to answer your question or was it misclassified? Your report will help improve Laya.",
        modal_comment_placeholder: "Optional comment or explanation...",
        modal_submit: "Submit Feedback",
        modal_cancel: "Cancel",
        toast_success: "Thanks. Your feedback was saved for retraining Laya.",
      }
    };

    window.openFeedbackModal = function(fid, type, title) {
      window._activeFeedbackFid = fid;
      window._activeFeedbackType = type;

      var modal = document.getElementById('fq-feedback-modal');
      var mTitle = document.getElementById('fq-modal-title');
      var mDesc = document.getElementById('fq-modal-desc');
      var mInfo = document.getElementById('fq-modal-fatwa-info');
      var mComment = document.getElementById('fq-modal-comment');
      var mSubmit = document.getElementById('fq-modal-submit-btn');
      var mCancel = document.getElementById('fq-modal-cancel-btn');

      var lang = window._currentLang || 'ar';
      var texts = window._i18n[lang] || window._i18n['ar'];

      if (type === 'up') {
        mTitle.innerText = texts.modal_up_title;
        mDesc.innerText = texts.modal_up_desc;
      } else {
        mTitle.innerText = texts.modal_down_title;
        mDesc.innerText = texts.modal_down_desc;
      }

      mInfo.innerText = '#' + fid + ' - ' + (title || '');
      mComment.value = '';
      mComment.placeholder = texts.modal_comment_placeholder;
      mSubmit.innerText = texts.modal_submit;
      mCancel.innerText = texts.modal_cancel;

      if (modal) modal.style.display = 'flex';
    };

    window.closeFeedbackModal = function() {
      var modal = document.getElementById('fq-feedback-modal');
      if (modal) modal.style.display = 'none';
      window._activeFeedbackFid = null;
      window._activeFeedbackType = null;
    };

    window.submitFeedbackModal = function() {
      var fid = window._activeFeedbackFid;
      var type = window._activeFeedbackType;
      var comment = (document.getElementById('fq-modal-comment') ? document.getElementById('fq-modal-comment').value : '');

      var payload = JSON.stringify({ fid: fid, type: type, comment: comment });

      var box = document.querySelector('#fq-fb-payload textarea, #fq-fb-payload input');
      if (box) {
        box.value = payload;
        box.dispatchEvent(new Event('input', { bubbles: true }));
        box.dispatchEvent(new Event('change', { bubbles: true }));
      }
      var trigger = document.getElementById('fq-fb-trigger');
      if (trigger) {
        var btn = trigger.tagName === 'BUTTON' ? trigger : (trigger.querySelector('button') || trigger);
        if (btn) btn.click();
      }

      closeFeedbackModal();
      var lang = window._currentLang || 'ar';
      var toastMsg = (window._i18n[lang] && window._i18n[lang].toast_success) || 'Saved!';
      window.showToast(toastMsg);
    };

    window.showToast = function(msg) {
      var toast = document.getElementById('fq-toast');
      if (!toast) return;
      toast.innerText = msg;
      toast.classList.add('show');
      setTimeout(function() {
        toast.classList.remove('show');
      }, 3500);
    };

    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') {
        window.closeFeedbackModal();
      }
    });

    function updateTheme() {
        var saved = null;
        try { saved = localStorage.getItem('fq-theme-mode'); } catch(e) {}
        var isDark = true;
        if (saved === 'light') {
            isDark = false;
        } else if (saved === 'dark') {
            isDark = true;
        } else {
            isDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
        }
        document.body.classList.toggle('dark', isDark);
        document.documentElement.classList.toggle('dark', isDark);
        var gApp = document.querySelector('gradio-app');
        if (gApp) gApp.classList.toggle('dark', isDark);
        var btn = document.getElementById('fq-theme-btn');
        if (btn) {
            var b = btn.tagName === 'BUTTON' ? btn : (btn.querySelector('button') || btn);
            b.innerText = isDark ? "Light" : "Dark";
        }
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', updateTheme);
    } else {
        updateTheme();
    }
    setTimeout(updateTheme, 150);
    setTimeout(updateTheme, 600);
})();
