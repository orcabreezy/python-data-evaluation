import enum
import sys
import os
from typing import IO, Literal, Union
import struct
from numbers import Number
import numpy as np

SBEM_DESCRIPTOR_ID: int = 0
SBEM_ESCAPE_ID: int = b'\255'


class DataType:
    def __init__(self, byte_size: int):
        self.byte_size = byte_size

    def parse(self, bytes: bytearray):
        raise NotImplementedError("this method is abstract")

class IntegerType(DataType):
    def __init__(self, byte_size: int, signedness: Literal['signed','unsigned']):
        super().__init__(byte_size)
        self.signedness = signedness
    
    def __str__(self) -> str:
        return ('u' if self.signedness == 'unsigned' else '') + 'int' + str(8 * self.byte_size)

    def parse(self, bytes: bytearray):
        return int.from_bytes(bytes[0:self.byte_size], byteorder='little', signed=(self.signedness == 'signed'))

class FloatType(DataType):
    def __init__(self, byte_size: int):
        super().__init__(byte_size)

    def __str__(self) -> str:
        return 'float' + str(8 * self.byte_size)

    def parse(self, bytes: bytearray):
        return struct.unpack('f', bytes[0:self.byte_size])



data_types: dict[str, DataType] = {
    'uint8': IntegerType(1, 'unsigned'),
    'uint32': IntegerType(4, 'unsigned'),
    'int32': IntegerType(4, 'signed'),
    'float32': FloatType(4),
}


class GroupArrangement:
    def __init__(self, grouping: list[int]):
        self.grouping = grouping


class Chunk:
    def __init__(self, id: int, length: int):
        self.id = id
        self.length = length

class DescriptorChunk(Chunk):
    def __init__(self, length: int, description: bytearray):
        super().__init__(id= SBEM_DESCRIPTOR_ID, length= length)
        self.payload = description
    
    def defining_id(self) -> int:
        return int.from_bytes(self.payload[0:2], byteorder='little')
    
    def description_type(self) -> 'DescriptionType':
        description_type_string = self.payload[2:7].decode('utf8')
        if description_type_string == '<PTH>': 
            return DescriptionType.PTH
        elif description_type_string == '<GRP>':
            return DescriptionType.GRP
        else:
            raise Exception(f'uknknown descrption type: {description_type_string}')
    
    def get_data_type(self) -> 'DataType':
        if self.description_type() != DescriptionType.PTH:
            raise Exception(f'description type: {self.description_type()} has no data type')
        
        # first find <FRM> marker
        i = 0
        while (i + 5) <= self.length:
            if self.payload[i:(i+5)] == b'<FRM>':
                break
            i += 1
        
        # i is now after the '<' character        
        i += 5

        # advance j to the end of the description
        j = i
        while self.payload[j] != 0:
            j += 1
        
        data_type_string = self.payload[i:j].decode('utf8')
        return data_types[data_type_string]
    
    def get_group_arrangement(self) -> 'GroupArrangement':
        if self.description_type() != DescriptionType.GRP:
            raise Exception(
                f'description type: {self.description_type()} does not define a group arrangement'
            )
        
        # set i and j to postion of '>' char
        grouping = []
        i, j = 6, 6
        while (self.payload[i] != 0):
            while (self.payload[j] != 44 and self.payload[j] != 0):
                j += 1
            
            grouping += [int(self.payload[i+1:j].decode('utf8'))]

            i = j
            j += 1
        return GroupArrangement(grouping)

    def __str__(self) -> str:
        id_str = f'id: {self.id}'
        len_str = f'len: {self.length:<3}'
        type_str = ''
        defining_str = ''

        match (self.description_type()):

            case DescriptionType.PTH: 
                type_str = f'type: PTH'
                if self.defining_id() == 54 or self.defining_id() == 55:
                    defining_str = f'defining: {'[' if self.defining_id() == 54 else ']'}'
                else:
                    defining_str = f'defining: {self.defining_id()} with {self.get_data_type()}'

            case DescriptionType.GRP:
                type_str = f'type: GRP'
                defining_str = f'defining: {self.defining_id()} with {self.get_group_arrangement().grouping}'


        return f'{id_str}, {len_str}, {type_str}, {defining_str}'
        
class DataChunk(Chunk):
    def __init__(self, id_: int, length: int, data: bytearray):
        super().__init__(id_, length)
        self.payload = data

class DescriptionType(enum.Enum):
    PTH = 0
    GRP = 1

def read_sbem_header(f: IO) -> bytearray:
    header_bytes = f.read(8)
    
    if header_bytes != b'SBEM0112':
        raise Exception(f'wrong file type: {header_bytes} should be SBEM0112')

    return header_bytes

def read_sbem_chunk(f: IO) -> 'Chunk':

    # read the chunk ID
    byte0 = f.read(1)
    id = None
    if byte0 < SBEM_ESCAPE_ID:
        id = int.from_bytes(byte0, byteorder='little')
    else:
        bytes_1_2 = f.read(2)
        id = int.from_bytes(bytes_1_2, byteorder='little')
    
    # read the chunk length 
    length = 0 
    byte0 = f.read(1)
    if byte0 < SBEM_ESCAPE_ID:
        length = int.from_bytes(byte0, byteorder='little')
    else:
        bytes_1_2_3_4 = f.read(4)
        length = int.from_bytes(bytes_1_2_3_4, byteorder='little')
    
    # read the chunk payload
    payload = f.read(length)

    if id == SBEM_DESCRIPTOR_ID:
        return DescriptorChunk(length, payload)
    else:
        return DataChunk(id, length, payload)

def decode_data(resolver: dict[int, list[DataType]], data: list[DataChunk]) -> list[list[int]]:

    output = []
    for dc in data:
        data_types = resolver[dc.id]
        parsed = []

        di = 0
        ti = 0
        while di < len(dc.payload) and ti < len(data_types):

            type = data_types[ti]
            data = dc.payload[ti: (ti + type.byte_size)]

            parsed += [type.parse(data)]

            di += data_types[ti].byte_size
            ti += 1


        output += [parsed]

    return output



def get_id_occurences(cs: list[int]) -> dict[int, int]:
    occs = {}

    for c in cs:
        if c in occs.keys():
            occs[c] += 1
        else:
            occs[c] = 1

    return occs


def resolve_groups(dcs: list[DescriptorChunk]) -> dict[int, list[DataType]]:
    groups = [g for g in dcs if g.description_type() == DescriptionType.GRP]
    pths = [p for p in dcs if p.description_type() == DescriptionType.PTH]

    resolver = { g.defining_id(): g.get_group_arrangement().grouping for g in groups}

    replacement = True

    while replacement:
        replacement = False

        for id_ in resolver.keys():
            new_definitions = []
            definitions = resolver[id_]

            for d in definitions:
                if d in resolver.keys():
                    replacement = True
                    new_definitions += resolver[d]
                else:
                    new_definitions += [d]
            resolver[id_] = new_definitions

    for id_ in resolver.keys():
        resolved_definitions = []

        for d in resolver[id_]:
            if d == 55 or d == 54:
                pass
            else:
                data_type = next(p.get_data_type() for p in pths if p.defining_id() == d)
                resolved_definitions += [data_type]

        resolver[id_] = resolved_definitions

    return resolver


class SampleSeries:
    def __init__(self, timestamp, data, interval):
        self.timestamp = timestamp
        self.data = data
        self.interval = interval
    
    def __getitem__(self, i):
        return (self.timestamp + i * self.interval, self.data[i])
    
    def __len__(self) -> int:
        return len(self.data)
    
def main() -> None:
    data_file_path = sys.argv[1]
    with open(data_file_path, mode='rb') as data_file:
        header = read_sbem_header(data_file)
        print(f'header: {header}')

        chunks = []
        
        while data_file.tell() < os.fstat(data_file.fileno()).st_size:
            chunk = read_sbem_chunk(data_file)
            chunks += [chunk]
        
        descriptors = [c for c in chunks if type(c) == DescriptorChunk]
        data = [c for c in chunks if type(c) == DataChunk]

        print()
        print('descriptors: -------------------------------')
        print()
        for descr in descriptors:
            print(descr)

        resolved_groups = resolve_groups(descriptors)
        for k in resolved_groups:
            print(f'{k}: {list(map(lambda i: str(i), resolved_groups[k]))}')

        print()
        print('data:---------------------------------------')
        print()
        print(f'found {len(data)} data_packets')

        occurrence_table = get_id_occurences([c.id for c in data])
        print(f'{'id':<6}|{'occurences':<12}')
        print('------|------------')
        for k in occurrence_table:
            print(f'{k:<6}|{occurrence_table[k]:<12}')
        # decoded = decode_data(resolved_groups, data)
        # print(list(map(lambda l: l[0], decoded)))

        print()
        lens, counts = np.unique([c.length for c in data], return_counts= True)
        print(f'{'length':<6}|{'occurences':<12}')
        print('------|------------')
        for i in range(len(lens)):
            print(f'{lens[i]:<6}|{counts[i]:<12}')



if __name__ == '__main__':
    main()
