import csv
import json
import math
import sys
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

try:
    import numpy as np
    from scipy.optimize import linprog
except ImportError as error:
    raise SystemExit('Не найдены библиотеки. Установите их командой: '
                     'python -m pip install numpy scipy matplotlib') from error


TARGET = 0.01
AB_STEPS = (0.05, 0.10, 0.12, 0.15, 0.20, 0.23)
TOLERANCE = 2e-8


@dataclass
class System:
    name: str
    lower: np.ndarray
    upper: np.ndarray
    b_lower: np.ndarray
    b_upper: np.ndarray

    def __post_init__(self):
        self.lower = np.asarray(self.lower, dtype=float)
        self.upper = np.asarray(self.upper, dtype=float)
        self.b_lower = np.asarray(self.b_lower, dtype=float)
        self.b_upper = np.asarray(self.b_upper, dtype=float)
        if self.lower.ndim != 2 or self.lower.shape[1] != 2:
            raise ValueError('Матрица должна иметь два столбца')
        if self.lower.shape != self.upper.shape:
            raise ValueError('Размеры границ матрицы различаются')
        if self.b_lower.shape != (len(self.lower),) or self.b_upper.shape != self.b_lower.shape:
            raise ValueError('Размер правой части не соответствует числу строк')
        if not all(np.isfinite(a).all() for a in
                   (self.lower, self.upper, self.b_lower, self.b_upper)):
            raise ValueError('Границы интервалов должны быть конечными')
        if np.any(self.lower > self.upper) or np.any(self.b_lower > self.b_upper):
            raise ValueError('Обнаружен интервал с отрицательным радиусом')

    @property
    def center(self):
        return (self.lower + self.upper) / 2

    @property
    def radius(self):
        return (self.upper - self.lower) / 2

    @property
    def b_center(self):
        return (self.b_lower + self.b_upper) / 2

    @property
    def b_radius(self):
        return (self.b_upper - self.b_lower) / 2


def input_systems():
    lower = np.array([[0.65, -1.30], [0.75, -1.24],
                      [0.80, -1.36], [-0.30, -1.18]])
    upper = np.array([[1.25, -0.70], [1.35, -0.68],
                      [1.40, -0.76], [0.30, -0.62]])
    b_lower = np.array([2.80, 2.90, 2.95, 1.85])
    b_upper = np.array([2.90, 3.00, 3.05, 1.95])
    return [System(f'Система {i}', lower[:n].copy(), upper[:n].copy(),
                   b_lower[:n].copy(), b_upper[:n].copy())
            for i, n in enumerate((2, 3, 4), 1)]


def generators(system):
    coefficients, constants, labels = [], [], []
    for i, (lower, upper) in enumerate(zip(system.lower, system.upper), 1):
        for choice in product((0, 1), repeat=2):
            vertex = np.where(choice, upper, lower)
            end_names = ', '.join('верхний' if q else 'нижний' for q in choice)
            coefficients.extend((vertex, -vertex))
            constants.extend((-system.b_lower[i-1], system.b_upper[i-1]))
            labels.extend((f'Строка {i}, нижняя образующая, концы: {end_names}',
                           f'Строка {i}, верхняя образующая, концы: {end_names}'))
    return np.asarray(coefficients), np.asarray(constants), labels


def row_tolerances(system, points):
    points = np.asarray(points, dtype=float)
    return (system.b_radius - np.abs(points @ system.center.T - system.b_center)
            - np.abs(points) @ system.radius.T)


def tol(system, points):
    return np.min(row_tolerances(system, points), axis=-1)


def maximum(system):
    g, c, labels = generators(system)
    constraints = np.column_stack((-g, np.ones(len(c))))
    result = linprog([0, 0, -1], A_ub=constraints, b_ub=c,
                     bounds=[(None, None)] * 3, method='highs',
                     options={'primal_feasibility_tolerance':1e-9,
                              'dual_feasibility_tolerance':1e-9})
    if not result.success:
        raise RuntimeError(f'Не удалось найти максимум для {system.name}; '
                           f'код решателя: {result.status}')
    point = result.x[:2]
    value = float(tol(system, point))
    affine_values = g @ point + c
    if abs(value-result.x[2]) > TOLERANCE:
        raise AssertionError('Результат линейной задачи не совпал с формулой функционала')
    if abs(value-float(affine_values.min())) > TOLERANCE:
        raise AssertionError('Образующие не совпали с формулой функционала')
    dual = -np.asarray(result.ineqlin.marginals)
    certificate_error = max(abs(float(dual.sum())-1),
                            float(np.max(np.abs(g.T @ dual))),
                            max(0.0, -float(dual.min())),
                            abs(float(dual @ c)-value))
    if certificate_error > 2e-7:
        raise AssertionError('Проверка двойственного сертификата оптимальности не пройдена')
    active = np.flatnonzero(np.abs(affine_values-value) <= TOLERANCE)
    return dict(point=point, value=value, active=active.tolist(),
                active_labels=[labels[i] for i in active],
                row_values=row_tolerances(system, point),
                dual=dual, certificate_error=certificate_error)


def change_radius(system, radius, center=None, k=0.0):
    center = system.center if center is None else np.asarray(center)
    radius = np.asarray(radius)
    if np.any(radius < -1e-12) or k < -1e-12:
        raise ValueError('Коррекция создаёт отрицательные радиусы')
    radius = np.maximum(radius, 0)
    k = max(0.0, float(k))
    return System(system.name, center-radius, center+radius,
                  system.b_lower-k, system.b_upper+k)


def uniform_a(system, epsilon):
    if epsilon > float(system.radius.min())+1e-12 or epsilon < 0:
        raise ValueError('Равномерное сужение превышает наименьший радиус матрицы')
    return change_radius(system, system.radius-epsilon)


def uniform_ab(system, epsilon, target):
    narrowed = uniform_a(system, epsilon)
    before = maximum(narrowed)
    k = max(0.0, target-before['value'])
    corrected = change_radius(narrowed, narrowed.radius, k=k)
    return corrected, dict(epsilon=epsilon, k=k, after_a=before['value'])


def first_reachable(builder, target, original, tolerance=2e-11):
    left, right = 0.0, 1.0
    if maximum(builder(right))['value'] < target-TOLERANCE:
        raise RuntimeError('Выбранный путь коррекции не достигает целевого запаса')
    if original['value'] >= target:
        return 0.0, builder(0.0)
    while right-left > tolerance:
        middle = (left+right)/2
        if maximum(builder(middle))['value'] >= target:
            right = middle
        else:
            left = middle
    corrected = builder(right)
    if maximum(corrected)['value'] < target-TOLERANCE:
        raise AssertionError('Погрешность поиска параметра коррекции слишком велика')
    return right, corrected


def a_correction(system, original, target):
    central = change_radius(system, np.zeros_like(system.radius))
    central_max = maximum(central)
    if central_max['value'] >= target-TOLERANCE:
        builder = lambda alpha: change_radius(system, (1-alpha)*system.radius)
        alpha, corrected = first_reachable(builder, target, original)
        return corrected, dict(method='Пропорциональное сужение с сохранением центров',
                               alpha=alpha, central_max=central_max['value'])
    point = original['point']
    capacities = system.radius @ np.abs(point)
    residual = system.b_center-system.center @ point
    if np.any(capacities <= 0) or np.any(np.abs(residual) > capacities+1e-10):
        raise RuntimeError('В выбранной точке нельзя разместить центры строк внутри исходной матрицы')
    shifts = residual[:, None] * system.radius * np.sign(point)[None, :] / capacities[:, None]
    center = system.center+shifts
    available = np.maximum(0, system.radius-np.abs(shifts))
    margins = system.b_radius-target
    if np.any(margins <= 0):
        raise ValueError('Для этой A-коррекции целевой запас должен быть меньше радиусов правой части')
    widths = available @ np.abs(point)
    scales = np.minimum(1, margins/np.maximum(widths, 1e-300))
    final = change_radius(system, available*scales[:, None], center=center)
    if np.any(final.lower < system.lower-1e-10) or np.any(final.upper > system.upper+1e-10):
        raise AssertionError('Скорректированная матрица вышла за исходные интервалы')
    builder = lambda alpha: System(
        system.name, system.lower+alpha*(final.lower-system.lower),
        system.upper+alpha*(final.upper-system.upper),
        system.b_lower.copy(), system.b_upper.copy())
    alpha, corrected = first_reachable(builder, target, original)
    return corrected, dict(method='Сужение со смещением центров внутри исходных интервалов',
                           alpha=alpha, central_max=central_max['value'],
                           center_shift=float(np.max(np.abs(corrected.center-system.center))))


def normalized_distortion(original, corrected):
    a_change = np.maximum(np.abs(original.lower-corrected.lower),
                          np.abs(original.upper-corrected.upper))
    b_change = np.maximum(np.abs(original.b_lower-corrected.b_lower),
                          np.abs(original.b_upper-corrected.b_upper))
    a_score = float(np.max(a_change/original.radius))
    b_score = float(np.max(b_change/original.b_radius))
    return dict(a=a_score, b=b_score, total=max(a_score, b_score),
                a_absolute=float(a_change.max()), b_absolute=float(b_change.max()))


def balanced_ab(system, target):
    cap = float(system.radius.min())
    a_scale = cap
    b_scale = float(system.b_radius.min())
    def difference(epsilon):
        _, parameters = uniform_ab(system, epsilon, target)
        return epsilon/a_scale-parameters['k']/b_scale
    if difference(cap) <= 0:
        epsilon = cap
    else:
        left, right = 0.0, cap
        for _ in range(42):
            middle = (left+right)/2
            if difference(middle) < 0:
                left = middle
            else:
                right = middle
        epsilon = (left+right)/2
    corrected, parameters = uniform_ab(system, epsilon, target)
    return corrected, parameters


def polygon(system, level=0.0):
    g, c, _ = generators(system)
    h, d = -g, c-level
    vertices = []
    for i, j in combinations(range(len(d)), 2):
        pair = h[[i, j]]
        if abs(float(np.linalg.det(pair))) < 1e-12:
            continue
        point = np.linalg.solve(pair, d[[i, j]])
        if np.all(h @ point <= d+TOLERANCE):
            if not any(np.linalg.norm(point-p, ord=np.inf) < 1e-7 for p in vertices):
                vertices.append(point)
    if not vertices:
        return np.empty((0, 2))
    vertices = np.asarray(vertices)
    middle = vertices.mean(axis=0)
    order = np.argsort(np.arctan2(vertices[:, 1]-middle[1], vertices[:, 0]-middle[0]))
    return vertices[order]


def area(vertices):
    if len(vertices) < 3:
        return 0.0
    return float(abs(np.dot(vertices[:, 0], np.roll(vertices[:, 1], 1))
                     -np.dot(vertices[:, 1], np.roll(vertices[:, 0], 1)))/2)


def make_case(source, key, title, system, parameters=None):
    optimum = maximum(system)
    vertices = polygon(system) if optimum['value'] >= -TOLERANCE else np.empty((0, 2))
    optimal_face = polygon(system, optimum['value'])
    return dict(key=key, title=title, system=system, parameters=parameters or {},
                optimum=optimum, vertices=vertices, area=area(vertices),
                optimal_face=optimal_face,
                distortion=normalized_distortion(source, system))


def analyze(system, target):
    original = make_case(system, 'original', 'Исходная система', system)
    optimum = original['optimum']
    cases = [original]
    diagnostics = {}
    if optimum['value'] < -TOLERANCE:
        cap = float(system.radius.min())
        endpoint = maximum(uniform_a(system, cap))
        denominator = float(np.abs(optimum['point']).sum())
        witness_e = ((target-optimum['value'])/denominator
                     if denominator > 0 else None)
        diagnostics = dict(uniform_limit=cap, uniform_max_at_limit=endpoint['value'],
                           uniform_point_at_limit=endpoint['point'],
                           epsilon_from_reference_formula=witness_e)
        k = target-optimum['value']
        b_system = change_radius(system, system.radius, k=k)
        cases.append(make_case(system, 'b', 'Расширение правой части', b_system, dict(k=k)))
        a_system, a_parameters = a_correction(system, optimum, target)
        cases.append(make_case(system, 'A', 'Коррекция матрицы', a_system, a_parameters))
        for epsilon in AB_STEPS:
            if epsilon <= cap+1e-12:
                ab_system, parameters = uniform_ab(system, epsilon, target)
                key = 'Ab_'+f'{epsilon:.2f}'.replace('.', '_')
                cases.append(make_case(system, key, f'Совместная коррекция, сужение {epsilon:.2f}',
                                       ab_system, parameters))
        ab_system, parameters = balanced_ab(system, target)
        cases.append(make_case(system, 'Ab_balanced', 'Совместная коррекция по выбранной мере',
                               ab_system, parameters))
    verify_cases(system, cases, target)
    corrected = [case for case in cases if case['key'] != 'original']
    best = min(corrected, key=lambda case: case['distortion']['total']) if corrected else original
    return dict(source=system, cases=cases, diagnostics=diagnostics, best=best['key'])


def verify_cases(source, cases, target):
    points = np.random.default_rng(4).uniform(-4, 4, size=(100, 2))
    for case in cases:
        system = case['system']
        g, c, _ = generators(system)
        if not np.allclose(tol(system, points), np.min(points @ g.T+c, axis=1), atol=1e-11):
            raise AssertionError('Формула функционала не совпала с минимумом образующих')
        if case['key'] != 'original' and case['optimum']['value'] < target-TOLERANCE:
            raise AssertionError('Коррекция не достигла целевого запаса')
        if len(case['vertices']):
            if float(tol(system, case['vertices']).min()) < -3*TOLERANCE:
                raise AssertionError('Вершина многоугольника не принадлежит допусковому множеству')
        if case['optimum']['value'] > 1e-7 and not len(case['vertices']):
            raise AssertionError('Не найдены вершины непустого ограниченного множества')
        if case['key'] == 'b':
            k = case['parameters']['k']
            if not np.allclose(tol(system, points)-tol(source, points), k, atol=1e-11):
                raise AssertionError('Не выполнено равенство сдвига при коррекции правой части')
        if case['key'] == 'A':
            if not np.array_equal(system.b_lower, source.b_lower) or not np.array_equal(system.b_upper, source.b_upper):
                raise AssertionError('Коррекция матрицы изменила правую часть')
            if np.any(system.lower < source.lower-1e-10) or np.any(system.upper > source.upper+1e-10):
                raise AssertionError('Коррекция матрицы не является вложенной')
        if case['key'].startswith('Ab_'):
            epsilon = case['parameters']['epsilon']
            k = case['parameters']['k']
            expected = tol(source, points)+epsilon*np.abs(points).sum(axis=1)+k
            if not np.allclose(tol(system, points), expected, atol=1e-11):
                raise AssertionError('Не выполнена формула совместной коррекции')


def num(value):
    return f'{float(value):.9f}'.rstrip('0').rstrip('.') if abs(value) > 5e-10 else '0'


def point_text(point):
    return '('+'; '.join(num(v) for v in point)+')'


def expression(coefficients, constant):
    return f'{num(coefficients[0])}·х₁ + ({num(coefficients[1])})·х₂ + ({num(constant)})'


def describe(analyses, target):
    lines = ['Лабораторная работа №3. Интервальный анализ. Вариант 4.',
             f'Целевой запас разрешимости: {num(target)}.',
             'Допусковое множество: для каждой матрицы из интервалов произведение Ах принадлежит интервалу правой части.',
             'Функционал: минимум по строкам от радиуса правой части минус модуль невязки центров минус радиусы матрицы, умноженные на модули координат.',
             'Мера искажения: наибольшее изменение конца интервала, делённое на исходный радиус этого интервала.',
             'Сравнение по этой мере относится к рассчитанным вариантам, а не ко всем возможным исправлениям данных.', '']
    for analysis in analyses:
        source = analysis['source']
        lines += [source.name, 'Исходные интервалы:']
        for i in range(len(source.lower)):
            row = '  '.join(f'[{num(a)}; {num(b)}]' for a, b in zip(source.lower[i], source.upper[i]))
            lines.append(f'Строка {i+1}: {row}; правая часть [{num(source.b_lower[i])}; {num(source.b_upper[i])}]')
        diagnostic = analysis['diagnostics']
        if diagnostic:
            lines += ['', 'Проверка применимости равномерной коррекции матрицы из образца:',
                      f"Предельное равномерное сужение: {num(diagnostic['uniform_limit'])}.",
                      f"Максимум при предельном сужении: {num(diagnostic['uniform_max_at_limit'])}."]
            if diagnostic['epsilon_from_reference_formula'] is not None:
                lines.append('Сужение по формуле для прежнего максимизатора: '
                             +num(diagnostic['epsilon_from_reference_formula'])+'.')
            if diagnostic['uniform_max_at_limit'] < 0:
                lines.append('Равномерное сужение с сохранением центров не устраняет пустоту множества; превышать допустимый радиус нельзя.')
        for case in analysis['cases']:
            system, optimum = case['system'], case['optimum']
            lines += ['', case['title']+':', f"Точка максимума: {point_text(optimum['point'])}.",
                      f"Максимум функционала: {num(optimum['value'])}.",
                      'Допусковое множество: '+('непусто.' if optimum['value'] >= -TOLERANCE else 'пусто.'),
                      'Значения строчных функционалов: '+point_text(optimum['row_values'])+'.',
                      'Активные аффинные образующие:']
            g, c, _ = generators(system)
            for index, label in zip(optimum['active'], optimum['active_labels']):
                lines.append('  '+label+': '+expression(g[index], c[index]))
            if case['key'] == 'A':
                p = case['parameters']
                lines += ['Способ коррекции: '+p['method']+'.',
                          f"Параметр пути коррекции: {num(p['alpha'])}.",
                          f"Максимум при замене коэффициентов их центрами: {num(p['central_max'])}."]
                if p['central_max'] < 0:
                    lines.append('Одного сужения любых радиусов при неизменных центрах недостаточно: поэтому центры смещены внутри исходных интервалов.')
            if 'epsilon' in case['parameters']:
                p = case['parameters']
                lines += [f"Равномерное сужение матрицы: {num(p['epsilon'])}.",
                          f"Максимум после сужения, до расширения правой части: {num(p['after_a'])}."]
            if 'k' in case['parameters']:
                lines.append(f"Расширение каждого конца правой части: {num(case['parameters']['k'])}.")
            if case['key'] != 'original':
                lines.append('Скорректированные интервалы:')
                for i in range(len(system.lower)):
                    row = '  '.join(f'[{num(a)}; {num(b)}]' for a, b in zip(system.lower[i], system.upper[i]))
                    lines.append(f'  Строка {i+1}: {row}; правая часть [{num(system.b_lower[i])}; {num(system.b_upper[i])}]')
            lines += [f"Площадь допускового многоугольника: {num(case['area'])}.",
                      'Вершины: '+('; '.join(point_text(p) for p in case['vertices']) if len(case['vertices']) else 'отсутствуют')+'.',
                      f"Нормированное искажение: {num(case['distortion']['total'])}.",
                      f"Ошибка двойственного сертификата: {optimum['certificate_error']:.3e}."]
        best = next(c for c in analysis['cases'] if c['key'] == analysis['best'])
        lines += ['', 'Наименьшее искажение среди рассчитанных вариантов: '+best['title']+'.',
                  f"Значение меры: {num(best['distortion']['total'])}.", '']
    return '\n'.join(lines)+'\n'


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, System):
        return dict(название=value.name, нижняя_граница_матрицы=value.lower.tolist(),
                    верхняя_граница_матрицы=value.upper.tolist(),
                    нижняя_граница_правой_части=value.b_lower.tolist(),
                    верхняя_граница_правой_части=value.b_upper.tolist())
    raise TypeError('Неподдерживаемый тип данных для сохранения')


def save_results(analyses, output, target, protocol):
    output.mkdir(parents=True, exist_ok=True)
    (output/'calculations.txt').write_text(protocol, encoding='utf-8')
    with (output/'results.json').open('w', encoding='utf-8') as stream:
        json.dump(dict(вариант=4, целевой_запас=target, результаты=analyses),
                  stream, ensure_ascii=False, indent=2, default=serializable)
    with (output/'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream, delimiter=';')
        writer.writerow(['Система','Состояние','Первая координата','Вторая координата',
                         'Максимум функционала','Сужение матрицы','Расширение правой части',
                         'Искажение матрицы','Искажение правой части','Общая мера искажения',
                         'Площадь множества','Способ коррекции матрицы'])
        for analysis in analyses:
            for case in analysis['cases']:
                p, optimum, score = case['parameters'], case['optimum'], case['distortion']
                writer.writerow([analysis['source'].name,case['title'],*optimum['point'],
                                 optimum['value'],p.get('epsilon',''),p.get('k',0),
                                 score['a'],score['b'],score['total'],case['area'],p.get('method','')])
    with (output/'generators.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream, delimiter=';')
        writer.writerow(['Система','Состояние','Образующая','Коэффициент первой координаты',
                         'Коэффициент второй координаты','Свободный член','Активна в максимуме'])
        for analysis in analyses:
            for case in analysis['cases']:
                g, c, labels = generators(case['system'])
                for i, label in enumerate(labels):
                    writer.writerow([analysis['source'].name,case['title'],label,*g[i],c[i],
                                     'да' if i in case['optimum']['active'] else 'нет'])


def bounds_around(points, minimum_width, padding=0.2):
    points = np.asarray(points)
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower+upper)/2
    width = np.maximum(upper-lower, minimum_width)*(1+2*padding)
    return center-width/2, center+width/2


def save_plots(analyses, output, grid):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError('Для графиков установите matplotlib: python -m pip install matplotlib') from error
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.unicode_minus':False})
    folder = output/'figures'
    folder.mkdir(exist_ok=True)
    for number, analysis in enumerate(analyses,1):
        all_points = []
        for case in analysis['cases']:
            all_points.append(case['optimum']['point'])
            all_points.extend(case['vertices'])
        low, high = bounds_around(all_points, np.array([0.6,0.6]), padding=0.25)
        xs, ys = np.linspace(low[0],high[0],grid), np.linspace(low[1],high[1],grid)
        xx, yy = np.meshgrid(xs,ys)
        points = np.stack((xx,yy),axis=-1)
        for index, case in enumerate(analysis['cases'],1):
            system, optimum = case['system'], case['optimum']
            values = tol(system,points)
            x, y = optimum['point']
            fig = plt.figure(figsize=(16,5.3),layout='constrained')
            surface = fig.add_subplot(1,3,1,projection='3d')
            surface.plot_surface(xx,yy,values,cmap='viridis',linewidth=0,alpha=.92,
                                 rcount=min(grid,65),ccount=min(grid,65))
            surface.scatter([x],[y],[optimum['value']],color='crimson',s=35,depthshade=False)
            surface.set(xlabel='х₁',ylabel='х₂',zlabel='Толерантность',title='Поверхность функционала')
            surface.view_init(elev=27,azim=-58)
            levels = fig.add_subplot(1,3,2)
            contour = levels.contourf(xx,yy,values,levels=22,cmap='viridis')
            fig.colorbar(contour,ax=levels,shrink=.8,label='Значение функционала')
            if float(values.min()) < 0 < float(values.max()):
                levels.contour(xx,yy,values,levels=[0],colors='black',linewidths=1)
            levels.scatter([x],[y],c='crimson',s=35,label='Точка максимума',zorder=5)
            if len(case['vertices']) >= 3:
                closed = np.vstack((case['vertices'],case['vertices'][0]))
                levels.plot(closed[:,0],closed[:,1],color='white',linewidth=1.5)
            levels.set(xlabel='х₁',ylabel='х₂',title='Линии уровня и граница нулевого уровня')
            levels.legend(loc='best',fontsize=8)
            plane = fig.add_subplot(1,3,3)
            vertices = case['vertices']
            if len(vertices) >= 3:
                plane.fill(vertices[:,0],vertices[:,1],color='cornflowerblue',alpha=.5,
                           edgecolor='navy',label='Допусковое множество')
                plane.scatter(vertices[:,0],vertices[:,1],color='navy',s=10)
                zoom_low, zoom_high = bounds_around(vertices,np.array([.005,.005]),padding=.25)
                plane.set(xlim=(zoom_low[0],zoom_high[0]),ylim=(zoom_low[1],zoom_high[1]))
            elif len(vertices):
                plane.plot(vertices[:,0],vertices[:,1],color='navy',marker='o',label='Граничное множество')
            else:
                plane.text(.5,.8,'Допусковое множество пусто',ha='center',transform=plane.transAxes)
                plane.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]))
            plane.scatter([x],[y],color='crimson',s=35,label='Точка максимума',zorder=5)
            plane.set(xlabel='х₁',ylabel='х₂',title='Допусковое множество: увеличенный вид')
            plane.ticklabel_format(useOffset=False,style='plain')
            plane.grid(alpha=.3)
            plane.legend(loc='best',fontsize=8)
            fig.suptitle(f"{system.name}. {case['title']}\nМаксимум: {num(optimum['value'])}; "
                         f"точка {point_text(optimum['point'])}",fontsize=12)
            fig.savefig(folder/f'system_{number}_{case["key"]}.png',dpi=150)
            plt.close(fig)
        print(f'Графики для системы {number} сохранены: {len(analysis["cases"])} шт.',flush=True)


def arguments():
    argv = sys.argv[1:]
    if argv in (['-h'],['--help']):
        print('Лабораторная работа №3. Вариант 4.\n'
              'Запуск: python lab3.py\n'
              'Параметры:\n'
              '  --no-plots        выполнить расчёты без построения рисунков\n'
              '  --output ПАПКА    каталог результатов; по умолчанию lab3_results рядом с программой\n'
              '  --delta ЧИСЛО     целевой запас; по умолчанию 0.01\n'
              '  --grid ЧИСЛО      размер сетки графиков; по умолчанию 101\n'
              '  --help            показать справку')
        return None
    target, grid = TARGET, 101
    output = Path(__file__).resolve().parent/'lab3_results'
    plots = True
    i = 0
    while i < len(argv):
        option = argv[i]
        if option == '--no-plots':
            plots = False
        elif option in ('--output','--delta','--grid'):
            i += 1
            if i == len(argv):
                raise ValueError('После параметра требуется значение: '+option)
            if option == '--output':
                output = Path(argv[i]).expanduser().resolve()
            elif option == '--delta':
                target = float(argv[i].replace(',','.'))
            else:
                grid = int(argv[i])
        else:
            raise ValueError('Неизвестный параметр: '+option+'; справка: --help')
        i += 1
    if not math.isfinite(target) or not 1e-6 <= target < 0.05-1e-10:
        raise ValueError('Целевой запас должен быть не меньше 0.000001 и меньше 0.05')
    if not 31 <= grid <= 501:
        raise ValueError('Размер сетки должен быть от 31 до 501')
    return target, output, plots, grid


def main():
    settings = arguments()
    if settings is None:
        return
    target, output, plots, grid = settings
    analyses = []
    for system in input_systems():
        analysis = analyze(system,target)
        analyses.append(analysis)
        original = analysis['cases'][0]['optimum']
        print(f"{system.name}: исходный максимум {num(original['value'])}, "
              f"точка {point_text(original['point'])}.",flush=True)
    protocol = describe(analyses,target)
    save_results(analyses,output,target,protocol)
    print('\n'+protocol,flush=True)
    if plots:
        save_plots(analyses,output,grid)
    print('Все проверки пройдены.',flush=True)
    print('Результаты сохранены: '+str(output),flush=True)
    print('Основной протокол: calculations.txt; сводная таблица: summary.csv; '
          'все образующие: generators.csv; полные данные: results.json.',flush=True)
    if plots:
        print('Рисунки сохранены в подпапке figures.',flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError,RuntimeError,AssertionError) as error:
        print('Ошибка: '+str(error),file=sys.stderr)
        sys.exit(1)
