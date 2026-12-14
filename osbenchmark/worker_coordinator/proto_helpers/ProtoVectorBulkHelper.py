import json

import cbor2
import numpy as np
from opensearch.protobufs.schemas import common_pb2

# extra-field-values: the vector goes outside the document, as packed little-endian floats in the request's
# extra_field_values (OpenSearch#20635), so the cluster never parses it from JSON
SUPPORTED_FORMATS = ("json", "cbor", "extra-field-values")


def _serialize_doc_dict(doc_dict, doc_format):
    """Serialize a Python dict to bytes in the specified format."""
    if doc_format == "cbor":
        return cbor2.dumps(doc_dict)
    return json.dumps(doc_dict).encode('utf-8')


class ProtoVectorBulkHelper:
    """Builds protobuf BulkRequests from dict-list bodies (vector data set format).

    Unlike ProtoBulkHelper which handles NDJSON bytes bodies, this helper
    handles the list-of-dicts body format produced by BulkVectorsFromDataSetParamSource:
        [action_dict, doc_dict, action_dict, doc_dict, ...]
    """

    @staticmethod
    def build_proto_request(params):
        """Build a protobuf BulkRequest from vector data set params.

        Consumed from params dictionary:
        * ``body``: list of alternating [action_dict, doc_dict, ...] pairs
        * ``index``: index name
        * ``document-format``: "json", "cbor" or "extra-field-values" (default "json")
        * ``field``: the vector field, for "extra-field-values"
        """
        index = params.get("index")
        doc_format = params.get("document-format", "json")
        if doc_format not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported document-format [{doc_format}]. Supported: {SUPPORTED_FORMATS}")

        body = params.get("body")

        # Extract index from action metadata if not directly in params
        if not index and body and len(body) > 0:
            action = body[0]
            for op_type in ("index", "create"):
                if op_type in action and "_index" in action[op_type]:
                    index = action[op_type]["_index"]
                    break

        request = common_pb2.BulkRequest()
        if index:
            request.index = index

        field = params.get("field")
        if doc_format == "extra-field-values" and not field:
            raise ValueError("document-format [extra-field-values] needs the vector [field]")

        # body is [action, doc, action, doc, ...]
        for action, doc_dict in zip(body[0::2], body[1::2]):
            request_body = common_pb2.BulkRequestBody()
            # the doc id from the action metadata (the data set row; search recall matches on it)
            metadata = action.get("index") or action.get("create") or {}
            if "_id" in metadata:
                request_body.operation_container.index.x_id = str(metadata["_id"])
            else:
                request_body.operation_container.index.CopyFrom(common_pb2.IndexOperation())
            if doc_format == "extra-field-values":
                doc_dict = dict(doc_dict)
                vector = np.asarray(doc_dict.pop(field), dtype="<f4")
                request_body.extra_field_values[field].float_array_value.binary_le.CopyFrom(
                    common_pb2.FloatBinaryLE(bytes_le=vector.tobytes(), dimension=len(vector))
                )
                request_body.object = _serialize_doc_dict(doc_dict, "json")
            else:
                request_body.object = _serialize_doc_dict(doc_dict, doc_format)
            request.bulk_request_body.append(request_body)

        return request

    @staticmethod
    def build_stats(response, params):
        if params.get("detailed-results"):
            raise Exception("Detailed results not supported for gRPC bulk requests")

        took = None
        error_count = 0
        success_count = 0
        if response.errors:
            error_count = params.get("size", params.get("bulk-size", 0))
        else:
            took = response.took
            for item in response.items:
                if item.index.status > 299:
                    error_count += 1
                else:
                    success_count += 1

        meta_data = {
            "index": params.get("index"),
            "weight": params.get("size", params.get("bulk-size", 0)),
            "unit": params.get("unit", "docs"),
            "took": took,
            "success": error_count == 0,
            "success-count": success_count,
            "error-count": error_count,
        }

        if error_count > 0:
            meta_data["error-type"] = "bulk"

        return meta_data
