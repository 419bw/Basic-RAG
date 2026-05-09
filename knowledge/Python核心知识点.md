# Python 核心知识点汇总

## 数据结构与内置类型

### 列表与元组的区别
列表（list）是可变对象，支持增删改操作；元组（tuple）是不可变对象，一旦创建不能修改。

列表常用操作：append、pop、insert、remove、sort
元组常用操作：只有count和index两个方法

```python
# 列表深拷贝 vs 浅拷贝
a = [[1, 2], [3, 4]]
b = a.copy()          # 浅拷贝，只拷贝第一层
c = copy.deepcopy(a)  # 深拷贝，递归拷贝所有层级
```

### 字典与集合
字典（dict）底层使用哈希表实现，键必须是可哈希的对象。集合（set）同样使用哈希表，存储唯一的元素。

```python
# 字典的setdefault妙用
cache.setdefault(key, []).append(value)

# 集合运算
union = set1 | set2      # 并集
intersection = set1 & set2  # 交集
difference = set1 - set2    # 差集
```

### 迭代器与生成器
迭代器实现了__iter__和__next__方法，生成器是使用yield关键字的函数，可以惰性计算。

```python
# 生成器表达式
gen = (x**2 for x in range(1000000))  # 不占用大量内存

# yield from 委托生成器
def chain(*iterables):
    for it in iterables:
        yield from it
```

---

## Python 高级特性

### 装饰器（Decorator）
装饰器本质是一个返回函数的高阶函数，用于在不修改原函数代码的情况下增强其功能。

```python
import functools

def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.4f}s")
        return result
    return wrapper

# 带参数的装饰器
def repeat(times):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for _ in range(times):
                result = func(*args, **kwargs)
            return result
        return wrapper
    return decorator
```

### 上下文管理器
使用with语句自动管理资源，典型应用是文件操作和锁的获取释放。

```python
# 类方式实现
class FileManager:
    def __init__(self, filename, mode):
        self.filename = filename
        self.mode = mode
        self.file = None

    def __enter__(self):
        self.file = open(self.filename, self.mode)
        return self.file

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

# contextlib 简化方式
from contextlib import contextmanager

@contextmanager
def managed_resource(*args, **kwargs):
    resource = acquire_resource(*args, **kwargs)
    try:
        yield resource
    finally:
        release_resource(resource)
```

### 元类（Metaclass）
元类是创建类的类，Python中一切皆对象，类本身也是元类的实例。

```python
class Meta(type):
    def __new__(cls, name, bases, namespace):
        # 可以在此处添加类级别的验证或修改
        if 'validate' not in namespace and 'process' not in namespace:
            raise TypeError(f"{name} must implement validate or process")
        return super().__new__(cls, name, bases, namespace)

class Base(metaclass=Meta):
    pass
```

---

## 面向对象编程

### 类的特殊方法
双下划线开头和结尾的方法是特殊方法，也叫魔术方法。

```python
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    def __len__(self):
        return 2

    def __bool__(self):
        return bool(self.x or self.y)
```

### 多继承与MRO
Python使用C3线性化算法确定方法解析顺序（MRO）。

```python
class A: pass
class B: pass
class C(A, B): pass

print(C.__mro__)  # 查看方法解析顺序
```

---

## 异常处理

### 异常链与_traceback
Python3支持在抛出异常时保留原始异常信息。

```python
try:
    age = int(input("请输入年龄: "))
except ValueError as e:
    raise ValueError("年龄必须是整数") from e
```

### 自定义异常
```python
class ValidationError(Exception):
    def __init__(self, field, message):
        self.field = field
        self.message = message
        super().__init__(f"{field}: {message}")
```

---

## 并发编程

### GIL（全局解释器锁）
Python的GIL导致多线程不能真正并行执行CPU密集型任务，但I/O密集型任务仍可受益。

```python
import threading
import asyncio

# CPU密集型：使用多进程
from multiprocessing import Pool

def cpu_bound(n):
    return sum(i*i for i in range(n))

with Pool(4) as p:
    results = p.map(cpu_bound, [10000000]*8)

# I/O密集型：使用异步
async def fetch(url):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()
```

### asyncio异步编程
```python
import asyncio

async def main():
    async with asyncio.TaskGroup() as tg:
        task1 = tg.create_task(fetch("http://example.com/1"))
        task2 = tg.create_task(fetch("http://example.com/2"))
        results = [task1.result(), task2.result()]

asyncio.run(main())
```

---

## Python 内存管理

### 引用计数与循环引用
Python使用引用计数管理内存，但循环引用需要通过垃圾收集器处理。

```python
import gc

# 手动触发垃圾回收
gc.collect()

# 弱引用避免循环引用
import weakref

class Cache:
    def __init__(self):
        self._cache = {}

    def get(self, key):
        return self._cache.get(key)

    def set(self, key, value):
        self._cache[key] = weakref.ref(value)()
```

### 内存池机制
Python为了避免频繁的小对象分配，使用内存池管理小块内存。

- 小于256字节的对象从内存池分配
- 大对象直接调用系统malloc

---

## 性能优化技巧

### 列表推导式 vs 生成器
列表推导式一次性生成所有元素，生成器惰性求值。

```python
# 列表推导式
squares = [x**2 for x in range(1000000)]  # 占用大量内存

# 生成器表达式
squares_gen = (x**2 for x in range(1000000))  # 内存友好

# 使用itertools
from itertools import islice, count
evens = islice((x for x in count() if x % 2 == 0), 100)
```

### functools.lru_cache
缓存装饰器避免重复计算。

```python
@functools.lru_cache(maxsize=128)
def fibonacci(n):
    if n < 2:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# 带过期时间的缓存
from functools import lru_cache
from time import time

def cached_with_ttl(ttl_seconds):
    def decorator(func):
        cache = {}
        @functools.wraps(func)
        def wrapper(*args):
            key = (args, func.__name__)
            if key in cache:
                result, timestamp = cache[key]
                if time() - timestamp < ttl_seconds:
                    return result
            result = func(*args)
            cache[key] = (result, time())
            return result
        return wrapper
    return decorator
```

---

## Python 3.10+ 新特性

### match语句（结构化模式匹配）
```python
def http_status(status):
    match status:
        case 200:
            return "OK"
        case 404:
            return "Not Found"
        case 500:
            return "Server Error"
        case int() as code if 400 <= code < 600:
            return f"Client Error {code}"
        case _:
            return "Unknown"
```

### 并集类型注解
```python
def process(items: list[int | str]) -> dict[str, int | str]:
    return {"result": items[0] if items else None}
```

### 错误链增强
```python
try:
    int("abc")
except ValueError as e:
    raise RuntimeError("转换失败") from e
```
