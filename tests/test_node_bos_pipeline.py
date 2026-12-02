from test_bos_optional import Tests
class NodePipeline(Tests):
 def setUp(self):
  super().setUp()
  self.cfg['async_prefetch']['node_shared_cache']=True
