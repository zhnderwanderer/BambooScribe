import io, zipfile,openpyxl
src={"ppt/slides/charts/chart1.xml":"BambooScribe 旧版 15,000 张按简测试，三个种子均值。原融合模型与本地重建模型对照。","ppt/slides/charts/chart2.xml":"BambooScribe reports/mdr_k1/README.md，2,400 对测试中得分前 500 名的跨篇同组候选数量。","ppt/slides/charts/chart3.xml":"BambooScribe reports/research_overview/holdout.csv，seen 与 at_least_one_unseen 的准确率。","ppt/slides/charts/chart4.xml":"BambooScribe reports/research_overview/centering/README.md，部分中心化时的跨篇未见平衡准确率。"}
with zipfile.ZipFile('candidate.pptx') as z,zipfile.ZipFile('formatted.pptx','w',compression=zipfile.ZIP_DEFLATED) as out:
  for item in z.infolist():
    k=item.filename
    b=z.read(k)
    if k.endswith('.xlsx') and '/embeddings/' in k:
      i=['package.xlsx','package2.xlsx','package3.xlsx','package4.xlsx'].index(k.split('/')[-1])
      w=openpyxl.load_workbook(io.BytesIO(b));s=w.active
      s['A1']=['模型','模型','候选组条件','减均值比例'][i]
      n=s.max_row+2
      s.cell(n,1,'来源');s.cell(n,2,src['ppt/slides/charts/chart%d.xml'%(i+1)])
      s.column_dimensions['A'].width=24;s.column_dimensions['B'].width=61
      for row in s.iter_rows():
        for c in row:
          if c.value is None: continue
          c.font=openpyxl.styles.Font(name="Microsoft YaHei",size=11,bold=c.row==1)
          if c.row==n: c.alignment=openpyxl.styles.Alignment(wrap_text=True)
      s.row_dimensions[n].height=65
      f=io.BytesIO();w.save(f);fixed=io.BytesIO()
      with zipfile.ZipFile(f) as wb,zipfile.ZipFile(fixed,'w',compression=zipfile.ZIP_DEFLATED) as outb:
        for elem in wb.namelist():
          val=wb.read(elem)
          if elem=='xl/worksheets/sheet1.xml': val=val.replace(b'<v>0.9157999999999999</v>',b'<v>0.9158</v>')
          outb.writestr(elem,val)
      b=fixed.getvalue()
    if k.endswith('/chart4.xml'): b=b.replace(b'sz="1425"',b'sz="1450"').replace(b'sz="1575"',b'sz="1600"')
    out.writestr(item,b)
