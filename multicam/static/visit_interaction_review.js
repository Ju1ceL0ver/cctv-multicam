function mountInteractionReview(data, pilot, video, trackLabel) {
    const model = data.interaction_review;
    const create = (tag, text) => {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        return node;
    };
    const button = (text, action) => {
        const node = create('button', text);
        node.type = 'button';
        node.onclick = action;
        return node;
    };
    const panel = create('section');
    const fields = create('fieldset');
    const visitor = create('select');
    const staff = create('select');
    const reviewed = create('input');
    reviewed.type = 'checkbox';
    const status = create('p');
    status.setAttribute('role', 'status');
    const metrics = create('p');
    const windowText = create('output');
    const marksText = create('output');
    const list = create('ul');
    const drafts = new Map();
    let draft, start, end;
    const absolute = () => Math.max(model.clock.start, Math.min(model.clock.end,
        Math.round((model.clock.start + video.currentTime) * 100) / 100));
    const fmt = sec => new Date(sec * 1000).toISOString().slice(11, 21);
    const labeled = (text, control) => {
        const label = create('label', text + ' ');
        label.append(control);
        return label;
    };
    const options = (select, preferred, except) => {
        select.replaceChildren();
        const ordered = [...data.visits].filter(v => v.id !== except)
            .sort((a, b) => Number(b.role === preferred) - Number(a.role === preferred));
        for (const track of ordered) {
            const role = {staff: 'сотрудник', customer: 'покупатель'}[track.role] || 'роль не определена';
            const option = create('option', trackLabel(track) + ' · ' + role);
            option.value = track.id;
            select.append(option);
        }
        if (select === staff) {
            const missing = create('option', 'Сотрудник без трека');
            missing.value = 'untracked';
            select.append(missing);
        }
    };
    function showScore(score) {
        if (!score?.reviewed_visits) {
            metrics.textContent = 'Метрики появятся после проверки первого диапазона.';
            return;
        }
        const pct = x => x === null ? '—' : Math.round(x * 100) + '%';
        metrics.textContent = [
            'Проверено диапазонов ' + score.reviewed_visits,
            'совпало ' + score.tp,
            'лишних ' + score.fp,
            'пропущено ' + score.fn,
            'точность ' + pct(score.precision),
            'полнота ' + pct(score.recall),
            'средняя ошибка начала ' + (score.start_mae_s === null ? '—' : score.start_mae_s + ' с'),
            'средняя ошибка конца ' + (score.end_mae_s === null ? '—' : score.end_mae_s + ' с'),
            'средняя ошибка длительности ' + (score.duration_mae_s === null ? '—' : score.duration_mae_s + ' с'),
        ].join(' · ');
    }
    function showDraft() {
        windowText.textContent = fmt(draft.start) + ' – ' + fmt(draft.end);
        marksText.textContent = [start, end].map(t => t === undefined ? '—' : fmt(t)).join(' – ');
        reviewed.checked = draft.reviewed;
        list.replaceChildren();
        for (const [i, ep] of draft.episodes.entries()) {
            const track = data.visits.find(v => v.id === ep.staff);
            const row = create('li', (track ? trackLabel(track) : 'Сотрудник без трека')
                + ' · ' + fmt(ep.start) + ' – ' + fmt(ep.end) + ' ');
            row.append(button('К началу', () => { video.currentTime = ep.start - model.clock.start; }),
                button('Убрать', () => { draft.episodes.splice(i, 1); showDraft(); }));
            list.append(row);
        }
    }
    function selectVisitor() {
        const id = visitor.value;
        if (!drafts.has(id)) {
            drafts.set(id, structuredClone(model.visits[id] || {...model.clock, reviewed: false, episodes: [], revision: 0}));
        }
        draft = drafts.get(id);
        start = end = undefined;
        options(staff, 'staff', id);
        showDraft();
    }
    function mark(key) {
        if (video.readyState < 1) {
            status.textContent = 'Подождите, пока откроется видео.';
            return;
        }
        status.textContent = '';
        if (key === 'start' || key === 'end') {
            draft[key] = absolute();
        } else if (key === 'episodeStart') {
            start = absolute();
        } else {
            end = absolute();
        }
        showDraft();
    }
    async function save() {
        fields.disabled = true;
        try {
            const r = await fetch('/api/wholevisits/interaction-review', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({day: data.day, pilot, id: visitor.value, evidence: model.evidence, ...draft}),
            });
            if (r.status === 409) {
                status.textContent = 'Данные обновились. Перезагрузите страницу и сверяйте по текущим номерам треков.';
                return;
            }
            if (!r.ok) throw Error('Проверьте границы диапазона и эпизодов.');
            const result = await r.json();
            Object.assign(draft, result.visit);
            showScore(result.score);
            status.textContent = 'Разметка сохранена.';
        } catch (error) {
            status.textContent = error.message;
        } finally {
            fields.disabled = false;
        }
    }
    options(visitor, 'customer');
    if (!visitor.options.length) return panel;
    visitor.onchange = selectVisitor;
    reviewed.onchange = () => { draft.reviewed = reviewed.checked; };
    fields.append(
        create('legend', 'Разметка консультаций'),
        labeled('Покупатель', visitor),
        labeled('Сотрудник', staff),
        create('p', 'Поставьте видео на нужный кадр и отметьте время кнопкой. Можно проверить часть ролика.'),
        button('Начало проверки', () => mark('start')),
        button('Конец проверки', () => mark('end')),
        windowText,
        create('br'),
        button('Начало эпизода', () => mark('episodeStart')),
        button('Конец эпизода', () => mark('episodeEnd')),
        marksText,
        button('Добавить эпизод', () => {
            if (!staff.value || start === undefined || end === undefined || start >= end
                || start < draft.start || end > draft.end) {
                status.textContent = 'Выберите сотрудника и отметьте начало и конец в пределах проверяемого диапазона.';
                return;
            }
            draft.episodes.push({staff: staff.value === 'untracked' ? null : staff.value, start, end});
            start = end = undefined;
            status.textContent = '';
            showDraft();
        }),
        list,
        labeled('Проверил весь выбранный диапазон', reviewed),
        button('Сохранить разметку', save),
    );
    panel.append(fields, status, metrics);
    const hints = model.short_contacts || [];
    if (hints.length) {
        const short = create('details');
        const rows = create('ul');
        short.append(create('summary', 'Короткие подходы для проверки · ' + hints.length), rows);
        for (const hint of hints) {
            const customerTrack = data.visits.find(v => v.id === hint.customer);
            const staffTrack = data.visits.find(v => v.id === hint.staff);
            if (!customerTrack || !staffTrack) continue;
            const row = create('li', trackLabel(customerTrack) + ' и ' + trackLabel(staffTrack) + ' ');
            row.append(button(fmt(hint.start) + ' – ' + fmt(hint.end), () => {
                visitor.value = hint.customer;
                selectVisitor();
                staff.value = hint.staff;
                start = hint.start;
                end = hint.end;
                video.currentTime = Math.max(0, hint.start - model.clock.start - 2);
                status.textContent = 'Границы предложены по записи. Сверьте их перед добавлением эпизода.';
                showDraft();
            }));
            rows.append(row);
        }
        panel.prepend(short);
    }
    if (model.stale) status.textContent = 'У ролика новые треки. Предыдущая разметка сохранена в архиве.';
    selectVisitor();
    showScore(model.score);
    return panel;
}
