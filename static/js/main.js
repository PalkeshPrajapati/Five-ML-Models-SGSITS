/* ═══════════════════════════════════════════════════════════════
   ML Models Hub — Client-side JavaScript
   ═══════════════════════════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {

    // ── Theme Toggle Logic ───────────────────────────────────────
    const themeToggleBtn = document.getElementById('theme-toggle');
    const themeIcon = document.getElementById('theme-icon');
    const themeText = themeToggleBtn ? themeToggleBtn.querySelector('.theme-text') : null;

    if (themeToggleBtn) {
        // Initialize UI based on current theme
        const currentTheme = document.documentElement.getAttribute('data-theme');
        if (currentTheme === 'light') {
            themeIcon.textContent = '🌙';
            themeText.textContent = 'Dark Mode';
        }

        themeToggleBtn.addEventListener('click', () => {
            const currentTheme = document.documentElement.getAttribute('data-theme');
            let newTheme = 'dark';
            
            if (currentTheme === 'light') {
                document.documentElement.removeAttribute('data-theme');
                themeIcon.textContent = '☀️';
                themeText.textContent = 'Light Mode';
            } else {
                document.documentElement.setAttribute('data-theme', 'light');
                newTheme = 'light';
                themeIcon.textContent = '🌙';
                themeText.textContent = 'Dark Mode';
            }
            
            localStorage.setItem('theme', newTheme);
        });
    }

    // ── Drag & Drop for file uploads ─────────────────────────────
    const dropZone  = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileName  = document.getElementById('file-name');

    if (dropZone && fileInput) {
        dropZone.addEventListener('dragover', e => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });

        dropZone.addEventListener('drop', e => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                if (fileName) fileName.textContent = e.dataTransfer.files[0].name;
                handleImagePreview(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files.length) {
                if (fileName) fileName.textContent = fileInput.files[0].name;
                handleImagePreview(fileInput.files[0]);
            }
        });
    }

    // ── Image Preview ────────────────────────────────────────────
    function handleImagePreview(file) {
        const previewDiv = document.getElementById('image-preview');
        const previewImg = document.getElementById('preview-img');
        if (!previewDiv || !previewImg) return;
        if (!file.type.startsWith('image/')) return;

        const reader = new FileReader();
        reader.onload = e => {
            previewImg.src = e.target.result;
            previewDiv.hidden = false;
        };
        reader.readAsDataURL(file);
    }

    // ── Form submission loading state ────────────────────────────
    const forms = document.querySelectorAll('#predict-form, #csv-form, #manual-form');
    forms.forEach(form => {
        form.addEventListener('submit', () => {
            const btn = form.querySelector('.submit-btn');
            if (btn) {
                const text   = btn.querySelector('.btn-text');
                const loader = btn.querySelector('.btn-loader');
                if (text) text.textContent = 'Processing…';
                if (loader) loader.hidden = false;
                btn.disabled = true;
                btn.style.opacity = '0.7';
            }
        });
    });

    // ── Animate bars on page load ────────────────────────────────
    const bars = document.querySelectorAll('.bar-fill');
    bars.forEach(bar => {
        const w = bar.style.width;
        bar.style.width = '0%';
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                bar.style.width = w;
            });
        });
    });

    // ── Smooth card hover tilt effect ────────────────────────────
    document.querySelectorAll('.model-card').forEach(card => {
        card.addEventListener('mousemove', e => {
            const rect = card.getBoundingClientRect();
            const x = (e.clientX - rect.left) / rect.width  - 0.5;
            const y = (e.clientY - rect.top)  / rect.height - 0.5;
            card.style.transform = `translateY(-6px) perspective(600px) rotateX(${-y * 5}deg) rotateY(${x * 5}deg)`;
        });
        card.addEventListener('mouseleave', () => {
            card.style.transform = '';
        });
    });

});
